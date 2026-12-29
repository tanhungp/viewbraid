# One-box search across connected cameras

This is the working research package for a consent-based, retrospective search. A user chooses one rectangle on a frame. The engine searches earlier and later footage, ranks up to five detections each second, and can withhold the location. It can also suggest five entire histories. The local tracker estimates position and size between observations. A forecast never counts as an observed identity.

## Start here

| Goal | Entry point |
|---|---|
| Watch on a phone | [CHIRLA-Field-Replay.mp4](demo/CHIRLA-Field-Replay.mp4) has no server dependency. The audio track is omitted. |
| Jump between examples | [CHIRLA-Field-Replay.html](demo/CHIRLA-Field-Replay.html) contains the same video, chapter buttons and four stills. Open the downloaded file in a browser. Some preview panes restrict media. |
| Understand the decision | [MTMC-Final-Report.pdf](MTMC-Final-Report.pdf) and [HANDOFF.md](HANDOFF.md) |
| Find an exact number | [summary.csv](results/summary.csv) has one row per selection, panel and approach. [metrics.json](results/metrics.json) includes subsets, resampling, return tests and assisted review. [paths.json](results/paths.json) scores entire histories. [overlap.json](results/overlap.json) separates box and identity errors. |
| Change the tracker | [Architecture](docs/architecture.md), [evaluation](docs/evaluation.md) and [data and usage notes](docs/notices.md) |
| Compare with earlier research | [history](history/) holds earlier reports and frozen reproduction archives. Work in the top-level mtmc package. |

Use Python 3.12 on Linux for the commands below. Run from this extracted folder. CLI options use two hyphens. The first command needs only the Python standard library and checks the release against its checksum manifest.

```sh
python3 scripts/verify_bundle.py
umask 077
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -v
python -m mtmc --help
```

The tests use tiny synthetic tracks and the bundled numerical trees. They require no videos, external calls or GPU. The tested runtime used Python 3.12.16, FFmpeg and ffprobe 7.1.6, curl and Intel OpenVINO CPU. Input acquisition needs curl and an internet connection. Decoding needs FFmpeg. The optional video build also needs libass, libx264, ffprobe and the DejaVu Sans fonts.

## Reproduce the short example

Review [data and usage notes](docs/notices.md) before enabling downloads. Use a new private directory. The four-view example fetches about 511 MB including the two upstream neural networks. Frozen association trees, route priors and operating points are already in models. Without the download flag the input command verifies the local files only.

```sh
export MTMC_CACHE="$PWD/private-inputs"
python -m mtmc inputs --download --which example --workers 2
python -m mtmc inputs --which example
python -m mtmc.dense --example --workers 2
python -m mtmc search --recording 025 --layout four --camera 4 --frame 2371 \
  --box 579 172 828 711 --method all --paths --out "$MTMC_CACHE/handoff.json"
```

The last command is the selection used in chapter four. For a rough box between reporting times, run the second example. A new search never overwrites an existing result.

```sh
python -m mtmc search --recording 025 --layout four --camera 6 --frame 2393 \
  --box 553 186 633 622 --method reranked --paths --out "$MTMC_CACHE/rough.json"
```

Coordinates are source pixels `x1 y1 x2 y2` with right and bottom exclusive. Frames start at 1. The reference is cropped from the exact requested frame and attached to the nearest one-second slot. A tie rounds forward. Time starts at zero. That slot has `seed=true`, with no scored return. Each other slot has a state of `returned` or `unknown` per method. The suggestions list may still be useful when the system abstains. Scores are ranking values. Interpret them only relative to the matching method and frozen policy. Camera numbers are local to this dataset.

The CLI returns all six methods by default. To compare one automatic policy with less query-time computation use `--method gallery10`. Use `--method reranked` or `--method all` for review and route experiments.

With `--paths`, the extra R2 timelines cover the full recording. Each element is a camera plus a rectangle, or null for a skipped observation. The seed is supplied separately. Exact paths are ordered by objective. Diverse alternatives deliberately discount repeated choices. Neither output is a guarantee that the system found a unique trajectory.

## Run the complete study

The input manifest specifies 76 files totalling 4,796,296,582 bytes. Reserve at least 10 GB for raw data, dependencies, private caches and partial transfers. The example cache can be reused for the remaining files. Run the extractor once per configuration. Monitor progress per camera. The full CPU run may take hours depending on hardware. Set workers according to resources. The two parallelism variables above prevent nested linear algebra threads from taking over the machine.

```sh
export MTMC_CACHE="$PWD/private-inputs"
export MTMC_RUN="$MTMC_CACHE/replication"
python -m mtmc inputs --download --workers 2
python -m mtmc inputs
python -m mtmc.dense --workers 4
python -m mtmc benchmark
python -m mtmc.routes --models "$MTMC_RUN/models"
python -m mtmc.audit
python -m scripts.check_replay --models "$MTMC_RUN/models"
```

The default benchmark loads the bundled trees and July cutoffs. It rebuilds transition priors from the two June annotation sets. The path pass uses the exported priors and checks the generated shortlists and scores against the benchmark before scoring whole histories. Inspect `$MTMC_RUN/results` and compare with the release. To refit, keep the same verified video cache and select a separate run directory.

```sh
export MTMC_RUN="$MTMC_CACHE/refit"
python -m mtmc benchmark --refit
python -m mtmc.routes --models "$MTMC_RUN/models"
python -m mtmc.audit
python -m scripts.check_replay --models "$MTMC_RUN/models"
```

Use `--models "$MTMC_RUN/models"` with search to try the refit. Refit, route, per-query and result artifacts under a run path are replaceable research outputs. Give each experiment a new run path. The decoder reuses existing observation files. The tracker reuses its per-rate cache. If you change preprocessing, model files, tracked features, thresholds or motion rules, use a fresh MTMC_CACHE or explicitly invalidate all affected derived files. Reuse only the verified sources. Never mix incomplete and completed runs.

## Rebuild the portable replay

After the four-view example is indexed, run the commands below in a working copy. The builder replaces the demo outputs. The first three segments reuse the measured local box traces in demo/local_boxes.json. Their original extraction is archived under history/reproduction/CHIRLA-Motion.zip. The final segment re-runs the frozen search and matches its selected boxes to annotations for the overlay.

```sh
python scripts/build_video.py
python scripts/build_handoff.py
python scripts/build_player.py
```

The rebuild creates four intermediate MP4s in demo and a masked grid under MTMC_CACHE. The distributed HTML includes the final film as embedded data. It does not need the intermediate files, a remote address or a web service. Review masking and permissions before any redistribution. The credits and licence must travel with excerpts.

## Boundaries

This is a benchmark and a reference implementation. The available clips are minutes long in a single environment. The scoring system is retrospective and can use future evidence. It has no live-stream endpoint. Dense local detections operate at up to 10 FPS. Expensive appearance descriptors and global search are evaluated once a second. The experimental data loader knows CHIRLA frame rates, camera IDs and synchronisation. New sites require a new adapter, validation and operating points. No raw recordings, per-person descriptor database, production credentials, third-party neural weights or proprietary tracking SDKs are bundled.

## Rebuild the report

The included report refers to this measured release. To reproduce its typesetting, install ReportLab 4.4.10 in a separate reporting environment, supply the Open Sans Regular, Bold and ExtraBold TTF files in the directory named by MTMC_FONTS, and run `python scripts/report.py` with FFmpeg available. The script reads the released results, editorial notes and portable video. Re-evaluate the wording and sample counts when publishing different experiments. Code formatting uses Ruff with pyproject.toml.

## Review a proposed correction

A balanced R2 search can add a single `review_request` to the JSON response. Read the second, actual source frame number and up to five proposed options. Each option is a tuple of the report second, camera and four pixel coordinates. Inspect the corresponding footage. If there is no match, leave the original results as they are. Only supply an option after explicit verification.

Here is the tested research fixture. Its option came from the annotation-based simulator. A real operator has to make this decision for themselves.

```sh
python -m mtmc search --recording 025 --layout four --camera 3 --frame 4743 \
  --box 681 176 802 624 --out "$MTMC_CACHE/proposal.json"
python -m mtmc search --recording 025 --layout four --camera 3 --frame 4743 \
  --box 681 176 802 624 --confirm 95 7 603 110 677 385 \
  --out "$MTMC_CACHE/confirmed.json"
```

The code rejects a different timestamp or a box that fails to match a unique proposed option. The original reranked series is preserved. The assisted series marks the correction as reviewed and recomputes the other times from the two references. The original path alternatives remain unassisted. The score cutoff remains the original R2 cutoff, which has no separate calibration for assisted decisions. A mistaken correction can harm tracking. Keep both outputs.

After the full study, run `python -m scripts.check_review --models "$MTMC_RUN/models"`. It compares one independently decoded correction against the simulated output and verifies the single-rate queries against joint scoring. For a cheaper query on an already indexed recording use `--method gallery5` or `--method gallery10`. These options skip the other motion rate and the re-ranker. Both consume the same 10 Hz detection cache. They do not reduce the extraction cost of this benchmark.
