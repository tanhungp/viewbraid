# Does the starting camera change the conclusion?

The inherited rough-selection generator draws from cameras 3, 4, 6 and 7
to permit exact pairing across the two search layouts. On the separate
date (006 and 007), only camera 3 among these has labels. All eligible
starts in that seven-view search consequently originate in **one** view.
A search from any camera is a different target population.

This additional sensitivity study was specified after inventory and
same-day inspection, while the locked 006 scores were running and before
opening 006 or 007 outcomes. It changes the distribution of requests only.
The original [decision](decision.md) and all fitted parameters remain frozen.

## Design

* Use seven cameras. Take every eligible participant, recording and source
  camera separately. From the off-grid labelled frames in that camera draw
  one uniformly from each third of the available sequence. The three blocks
  use ordered eligible frames and can have different durations. Skip empty
  blocks. Keep every seed whose nearest report is on the shared clock.
* Reuse the clipping, minimum label size and independent rough rectangle
  perturbations of the original generator. Use numpy's default generator
  seeded with `[93, recording, participant, camera]` as integers. Consecutive
  selections for a given participant and camera share that generator. Do
  not require a successful detection or a matching track at the click.
* Run **gallery10**, **listwise**, **listwise_generic**,
  **listwise_permuted** and **survival** on identical boxes and measurements.
  Evaluate the separate-date and same-day panels, then the historical and
  stress panels as context. Use both report detectors independently. Keep
  the original 020 decision policies. The topology controls change the
  learned spatial evidence or lookup keys in the short-range graph only.
* Report the number of starts and participating keys, the candidate ceiling,
  first choice, top five, wrong and rival seconds, ten-tick continuity and
  recovery. Break out labelled ticks with no target label in the source
  camera. Summarize by source camera and include a mean giving each
  participant equal weight and each available source camera equal weight
  within a participant. The pooled count gives more weight to people with
  more starting views. Retain the same paired participant resampling as the
  original study. Report individual recordings as well as pooled comparisons.

These requests reuse recordings and people. They probe a selection bias
in the original benchmark and add no new test days. A high score can
still reflect repeated views of one source or a few stationary subjects.

## Reproduction

The [study guide](replicate-study.md) includes the new draws and pipeline
stage. This stage uses the frozen parameters under `benchmarks/frozen/`
even if another run root is specified. The original study and continuity
outputs allow a separate parity check. Use the original environment for
the following checks. Historical starts are not part of model training.

```sh
python -m benchmarks.source_views verify --panels historical
MTMC_CACHE="$PWD/.local/rtdetr" MTMC_RUN="$PWD/.local/alt" \
  python -m benchmarks.source_views verify --panels historical --detector rtdetr
```

The checker compares the first original rough start in each historical
session through the reduced and full pipelines. It checks every non-seed
rank, first box, rival flag and decision statistic before calibration.
The aggregate tables mark the new rows with `comparison=source_views`.
The JSON archive also retains `by_camera`, `by_recording` and `balanced`.
