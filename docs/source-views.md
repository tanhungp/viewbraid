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

## Interpreting the change in requests

There were 81 starts on the separate date, 111 on the same day, 309 on
025/026 and 150 on 024. The separate-date participants increased from
five to seven. The original and new generators use different random draws.
Even the 27 camera-3 requests are different. On those new camera-3 requests
with the original detector the listwise difference was +0.432 points,
compared with −2.665 points on the original camera-3 requests. The reversal
cannot be assigned exclusively to adding more cameras.

A post-hoc audit of the longest same-rival interval stores only summary
counts and overlaps in `longest_rival`. In the expanded 006/007 comparison
with RT-DETRv2 the listwise ranker returned **one other labelled person for
201 consecutive report seconds**. The initial camera-1 selection had IoU
0.760 with its intended label and 0.086 with the later rival. The target
was labelled in 139 of those seconds, with a matching candidate in 124.
It appeared among the five suggestions in 113 but never ranked first.
The median first-choice forecast was 0.920. All 201 errors also passed
the strict cutoff. Both the generic and permuted route controls and the
learned local continuation variant followed that same rival. The original
gallery followed other rivals for 191 of those seconds. This is evidence
of a persistent selection error shared across many related hypotheses.
No new rule was fitted to that case.

## Follow-up on the alternate detector

The original comparison is complete. The alternate detector and the
already fitted stacked `association` model performed well on the original
27 starts. That is a secondary observation. It would be misleading to
recommend that combination without checking how it behaves on starts
outside camera 3 and on the longer recording. This follow-up is **post
hoc**, decided after seeing the 201-second failure above. It will not
change the primary test, any fitted model, threshold, query or time.

Run the frozen `direct`, `association`, `association_generic` and
`permuted` scores on all 651 existing seven-camera starts for each detector.
Use the main study's exact edge models and seed-77 camera lookup shuffle.
Compare with the unchanged gallery and listwise scores on the same boxes.
Check pairings by query and by recording. Report complete ten-second
windows, top-1 when the starting camera has no target label, balanced
and matched claim counts and uninterrupted rival time. Include outcomes
on the longest listwise rival period and on the association model's own
worst period, even if it performs worse. Keep the follow-up in the
separate `source_robustness` group. These results cannot provide an
independent re-test of the better-looking variant.

### Does the result depend on observing everything?

Use the existing controlled-outage protocol to run the unchanged
`association`, `association_generic` and `listwise_generic` scores on
the same isolated measurements as `gallery10`, `listwise` and `diffusion`.
Do this separately with the two detector caches, using the original rough
starts for 025/026, 001/002 and 006/007. Assess sensitivity to exact
source boxes as well. For each withheld interval, compare the first five
measured-clock reports across it to those same report times in the
unmodified clip. The three middle intervals are removed together.
Include the episode count, presence of labels and candidates, raw and
accepted recovery, consecutive correct claims and rival exposure. Confirm
the original measurements are unchanged. This is an extension of the
post hoc diagnostic, with no further fitting or policy changes. All
such results are retrospective. The far side of a gap can contribute
to a whole-clip query embedding.
