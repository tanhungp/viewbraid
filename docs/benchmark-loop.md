# Development and evaluation loop

**Use synthetic scene 070 to debug blind returns and 073 to stress
overlap.** Keep the existing CHIRLA replay for checking the actual visual
models. The new synthetic controls compare two simple geometry rules
on annotation boxes. All three evaluations answer different questions.

## Run locally

From the repository root with Git, Python 3.12, uv and curl, use
`--download` once. Files live under ignored `.local/benchmark-loop/`.
The four pinned development files total 82,121,334 bytes. No video,
weights, paid service or extra dependency is needed for the synthetic run.

```sh
umask 077
uv run --frozen python -m benchmarks.loop dev --download
uv run --frozen python -m benchmarks.loop dev
```

After a change to [the controls](../benchmarks/loop.py), use the offline
command. It rechecks file lengths and SHA-256, then replaces `dev.json`
in about three seconds on the development Mac. The report records Git
revision and dirty state. Save comparison runs separately at clean commits.
Keep the fixed reference, box filter, start rule, decision gate, clock and
[split](../benchmarks/smartspaces.py) unchanged during a paired comparison.
Test with `uv run --frozen pytest -q tests/test_loop.py tests/test_smartspaces.py`.

For a change to the **actual CHIRLA search**, run the following against
the existing seven-camera RT-DETRv2 cache. This separately replays the
original compact suite on already seen recordings 025 and 026. It does
no fitting or downloading. A fresh checkout needs the [full study inputs
and RT overlay](replicate-study.md#full-inputs-and-comparison-encoders)
for those recordings. Keep the remaining source labels for the overlap
audit. Set `MTMC_CACHE` if the RT cache is outside `.local/rtdetr`.

```sh
uv run --frozen python -m benchmarks.loop measured
```

Read `replay/historical_seven_rtdetr.json` under the same output directory.
For each change, compare the same inputs first. Check missing proposals,
raw accuracy, ten-second continuity, accepted correct and wrong claims,
and longest same-rival runs. Recheck at the same claims per query. The
matched budget uses retrospective ranks from the original score history.
A gain that needs more claims or lengthens errors merits separate review.

## Reserve the holdout

Use only `dev` or `measured` during iteration. Before a single confirmatory
comparison, commit the candidate, reference, acceptance rule, thresholds,
metrics and exclusions. Write down its full Git SHA. Only then should
the evaluator set `LOCKED_COMMIT` to that recorded literal and run

```sh
uv run --frozen python -m benchmarks.loop holdout --locked-commit "$LOCKED_COMMIT" --download
```

This requires a clean checkout at that commit. It verifies the three
reserved simulations together (114,616,789 bytes), writes a local
`holdout.commit` receipt before parsing and reports to `holdout.json`.
Replay the same commit offline without `--download`. The guard prevents
accidental reuse in this cache. A fresh clone cannot detect prior exposure.
After inspection the scenes count as seen. If the handoff sample is small,
report the limitation and keep the original split. The reserved data have
not been opened for this development pass.

## Screen before scoring

Can we test a return after the target disappears from **all** annotated
views, across more than a handful of subjects? The [previous
test](results.md) had just two disjoint changes among 13 transitions at
1 Hz. A different camera at the next sampled second can mean continuous
coverage by another view. A missing label does not prove physical absence.

Use NVIDIA's [Physical AI Smart Spaces, MTMC Tracking 2024](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/blob/d38193be60906679124732a4be9a6516821e2bed/README.md),
synthetic people only. The public release includes test labels. Use the
following custom split, independent of the closed challenge leaderboard.

| Role | Whole scenes | Rationale |
| --- | --- | --- |
| Development | 073, then 070 | Synchronized retail and accessible storage, then a smaller 10-camera contrast outside that group |
| Reserved | 067, 075, 090 | Fixed before reading any labels, drawn from three separate number ranges, including a second retail simulation |

Avoid 071 due to the publisher's corruption warning. Use all available
cameras of each included scene. Leave the reserved inputs unopened during
development. Different scene numbers alone do not prove different sites,
scripts or avatars. Do not identify a numeric ID across simulations.

1. Inspect the smaller text annotations and calibration first. Check
   integrity, camera coverage, frame ranges, duplicate keys, valid boxes
   and usable ground-plane transforms. No video is required to count labels.
2. Count distinct label transitions forward once, before choosing
   queries. Compare adjacent **sets** of visible cameras. Separate instant
   switches, interrupted returns to shared views and returns to disjoint
   views. Count camera-local gaps with continuing coverage elsewhere.
3. The main diagnostic is at least 60 consecutive missing frames at 30 Hz
   across **every** camera between disjoint observed endpoints. Count
   affected identities and where five seconds of follow-up fit. Show
   duration bins and distinguish right-censored endings. A 1 Hz sample
   alone cannot certify this interval.
4. Use 20 such complete events across at least five identities in development
   as a practical minimum for debugging. This is a screening heuristic.
   Report failure and retain weaker cases as controls. For evidence about
   generalization we also need replication across sessions and sites.
5. Keep association, proposal availability, continuity and incorrect returns
   separate. Compare paired methods on the same queries, candidates and
   clock. Do not reuse this screen or the previous research panels for a
   fresh confirmatory claim. Freeze scoring choices before opening a holdout.

## Alternatives and rights

* NVIDIA labels the [public deposit](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces)
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit NVIDIA,
  [Wang et al., Physical AI Smart Spaces](https://arxiv.org/abs/2610.02580)
  and [Wang et al., The 8th AI City Challenge](https://openaccess.thecvf.com/content/CVPR2024W/AICity/papers/Wang_The_8th_AI_City_Challenge_CVPRW_2024_paper.pdf).
  See the deposit for the full citation list. Adaptations include counting
  joint visibility and evaluating sampled annotations. No endorsement is
  implied. Use only this public release, outside the separate challenge
  agreement. The [label rules](https://www.aicitychallenge.org/2024-faqs/)
  can omit partially visible objects.
* [WiseNET](https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453/) is a promising
  real complement. There are 11 sets from one building, six cameras, door
  regions and a building model. Table 1's 73 camera-minutes correspond
  to about 13 min 40 s of synchronized elapsed time. The authors document
  written consent, synchronized clocks and IDs shared across cameras only
  within a set. PT-MAN records room occupancy intervals. PD-MAN labels
  visible boxes every fifth frame, copying them forward. Room presence
  alone cannot establish a visible box. The [4TU record](https://data.4tu.nl/v2/articles/12714416/versions/1)
  and [DataCite](https://api.datacite.org/dois/10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44)
  list CC0. The v1 ZIP's `wisenet_dataset/LICENSE.txt` specifies
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  and asks for advance notification of derived-data publication.
  The README says 69 tracks and the paper says 77. Defer pending
  clarification. Inspected only archive metadata and the licence and README.
* [MTMMC](https://sites.google.com/view/mtmmc) has a campus and a factory,
  with mixed camera overlap. Its signed application is outside this pass.
  [MTA](https://github.com/schuar-iosb/mta-dataset#getting-the-dataset)
  requires an access request and a game purchase commitment. Exclude both.
  Keep [CHIRLA](../data/README.md) as a separate, already seen real benchmark.

## Paired development protocol

The following controls were chosen after the annotation screen and
before comparing any predictions.

* Simulate one forward query per scene-local identity at its earliest
  labelled whole second (original zero-based frame divisible by 30).
  Select its largest box, breaking area ties by camera then coordinates.
  Exclude that tick and all earlier ticks. Report identities that have no
  sampled label or no labelled follow-up. Score to the end of the common
  label span, including any blank tail.
* Keep all reference labels for grading. Supply the two controls with
  exactly the same ID-stripped annotation boxes at least 96 px tall.
  This fixed size cut creates some missing observations for testing the
  counters. It is a simulation with no background false positives and
  no measured detector. Withhold all IDs and reference world positions
  from the controls. Order boxes by camera and geometry.
* Project bottom centres onto the floor using the inverse camera
  homography. Rank by distance from the seed point (fixed) or from the
  last accepted point (rolling). Both start with the same seed. Return
  only the nearest candidate within 2 m. Neither uses future reports.
  The 2 m gate is an uncalibrated control. It does not grow with the gap.
* Compare raw first choices over all labelled query-seconds and again
  over those with an eligible target. Also measure accepted correct,
  lost labels, withholding, claims while unlabelled, longest same-rival
  run, intact ten-second windows, and correct returns in the five sampled
  reports starting at or after a complete disjoint gap return. Grade
  each label event once per scene and keep events with no matching
  proposal in the denominator. Some follow-up windows overlap.
* Report the paired rolling minus fixed difference, with the original
  10,000 resamples of identities within each scene (seed 5621).
  Keep simulations separate. Ticks, overlapping windows and transitions
  are dependent. This sensitivity check cannot estimate uncertainty
  between sites. Match the fixed policy's number of claims per query as
  a retrospective diagnostic. Never choose cutoffs on the reserved data.

These controls test the scoring loop. They cannot measure visual
re-identification, establish that a layout helps, or predict performance
on real video. The previous CHIRLA retrieval models rely on their own
camera layout, features and fitted policies.

## Development results

### Which scene actually has gaps?

| Native 30 Hz audit | 070 | 073 |
| --- | ---: | ---: |
| Cameras / scene-local identities | 10 / 24 | 16 / 32 |
| Label boxes | 448,431 | 1,408,960 |
| Identity-frames in multiple views / any view | 69,916 / 370,718 | 464,521 / 682,208 |
| Single-camera gaps ≥2 s with continuous coverage elsewhere / all local gaps ≥2 s | 91 / 850 | 1,518 / 3,115 |
| Immediate disjoint switches without a gap | 4 | 30 |
| Bounded gaps ≥2 s in every view | 553 | 227 |
| Of these, disjoint endpoint camera sets | 419 | 101 |
| With 150 frames of follow-up / identities contributing | 419 / 24 | 100 / 28 |
| Distinct ordered camera-set pairs among these | 34 | 12 |
| No endpoint camera pair ever jointly labelled the same identity | 281 | 0 |
| Also continuously labelled for 5 s on both sides | 140 | 0 |

The last two rows are follow-up diagnostics. Absence of observed overlap
does not establish physically disjoint camera fields. The 140 events
cover all 24 simulated identities. Every one of these windows had a
retained target proposal. By contrast, only 404 of all 419 windows
in 070 contained even one sampled target label and 377 had a proposal.
Multiple transitions of a single identity are dependent. The CHIRLA
13-event diagnostic used different timing and inclusion rules.

Both files contain some label at every frame from 2 to 23,993 inclusive,
yielding 799 whole-second reports per simulation. All sensors declare
30 Hz. Camera, frame and ID keys are unique. Same-frame world coordinates
agree across views. Maximum consecutive labelled speeds were 1.643 and
1.628 m/s respectively. The supplied ground-plane matrices are invertible
and agree with the camera projections. Median / 95th percentile distance
of sampled box feet from annotated positions was 0.165 / 0.779 m in 070
and 0.171 / 3.721 m in 073. We keep the source box dimensions, including
the observed one-pixel boundary excess, and reject larger overruns.

This verifies the **label clock**. Video decoding, actual frame offsets,
field-of-view geometry and the cause of any missing label remain unchecked.
For example, camera 668 in 073 has no labels after frame 13,118. An
inactive view and missing annotations cannot be distinguished here.

### Geometry controls

| Scene / control | Raw top-1 / labelled | Intact 10 s / windows | Correct after gap within 5 reports / events | Same-rival maximum |
| --- | ---: | ---: | ---: | ---: |
| 070 fixed | 1,004 / 12,323 | 197 / 7,671 | 9 / 419 | 55 s |
| 070 rolling | 943 / 12,323 | 280 / 7,671 | 6 / 419 | 115 s |
| 073 fixed | 2,108 / 22,675 | 688 / 18,976 | 4 / 100 | 185 s |
| 073 rolling | 2,285 / 22,675 | 1,191 / 18,976 | 3 / 100 | 250 s |

All 56 starts had labelled follow-up. A retained proposal existed for
11,705 / 12,323 labelled seconds in 070 and 20,799 / 22,675 in 073.
Missing proposals, ranking misses and correct choices withheld sum to
lost labelled seconds. The return column requires an **accepted** hit,
without resetting the search on departure. Rolling minus fixed raw top-1
was −0.495 percentage points [−2.980, +2.494] in 070 and +0.781
[−1.089, +2.923] in 073. Intervals use the 2.5th and 97.5th percentiles.
At the same per-query claim counts, rolling made 2,842 rival claims
versus 2,825 in 070 and 6,718 versus 6,700 in 073. Geometry alone readily
drifts. Keep this as a negative control.

### Real measurements on seen data

The RT replay matched stored rankings and choices on 48 rough starts
from 10 participant keys. It had 10,789 measurable seconds out of 10,932
labelled and 12,567 elapsed. Gallery and association got 7,924 and 8,657
first choices right. The paired difference was +6.705 points
[+1.916, +11.566]. Their default policies made 509 and 547 rival
claims at 5,145 and 7,639 total claims. Matching the gallery's count
per query gave 509 versus 336 rival claims and longest runs of 121
versus 69 seconds. These retrospective comparisons reproduce historical
evidence. See the [earlier limitations](results.md).

The next useful experiment is a **bounded measured** comparison on
synthetic scene 070 with fixed detections and one change to the layout
cue. Verify the video clock against labels first. Include a shuffled
layout control, assess recovery and wrong-person runs at equal coverage,
and repeat on 073 before selecting a candidate for the reserved scenes.
Separate, consented real sessions would still be needed to assess transfer.
