# Research handoff

**Keep the frozen 10 Hz gallery as the reference.** In the test chosen
before seeing the new recordings, the learned listwise model got 148 fewer
first choices right. Changing the report detector helped much more than
changing route preferences. The most promising candidate for a new test is
RT-DETRv2 report measurements with the stacked association model. It still
made a continuous **281-second wrong-person error** on a broader set of
starts in the stress recording. No version has established reliable
long-duration recovery.

## What the experiment answers

A user selects one rectangle. Given a synchronized recording, the task
is to find that person at each earlier and later report. Each second has
one highest-ranked measured box, if there is a proposal, and the option
to return no location. Multiple views can be correct at once. No claim
can be made inside a stretch with no observations. This is a single-query
retrieval task. Full-scene HOTA and IDF1 would require complete tracks
for all detections and a different evaluation protocol.

* The [locked plan](decision.md) uses one rough crop at the original
  off-grid frame. Exclude the nearest report in every view. Match boxes
  to labels one-to-one per camera at IoU 0.50. A labelled tick with no
  matching measurement still counts as a miss. Raw top-k ignores the
  decision to withhold. Top-5 assumes an oracle could select the right box.
* Fit on 000 and 004, calibrate on 020, keep whole recording groups together
  across cameras. The historical 025/026 and stress 024 results were already
  seen. The same-day test 001/002 and the primary separate-date test 006/007
  were unopened at the [decision lock](study-plan.md), tag `study-v1-lock`.
  The [source and clock audit](../data/README.md) describes the different
  official benchmark split. No official CHIRLA score is claimed.
* The primary clips total 458 synchronized seconds. All 27 original starts
  were from camera 3 and span just five participant keys. Of 6,093 elapsed
  query-seconds, 5,553 have at least one target label. The same physical
  seconds are counted across searches. Six of the seven participant keys
  in those recordings were seen in training or calibration. Only three
  original starts with 369 labelled seconds used the remaining key.
* Resample participant keys with all their starts and both recordings
  paired, 10,000 times with seed 5621. Report the 2.5th and 97.5th
  percentiles. These intervals describe sensitivity to the sampled people.
  They cannot estimate variation between sites, seasons or new wardrobes.

## Frozen comparison and strongest secondary result

Each row uses the **same 5,553 labelled seconds**. RT replaces detections
at the reporting instants only. The nine intermediate motion samples in
each second still come from the Intel pipeline. Each alternative detector
has its own fitted parameters and calibration. Keep the association and
measurement changes separate.

| Inputs and method | Correct first | Top-1 | Top-5 | Intact 10 s | Change vs same-input gallery, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intel gallery10 | 3,270 | 58.887% | 74.266% | 41.899% | Reference |
| Intel listwise, primary | 3,122 | 56.222% | 69.656% | 38.884% | −2.665 [−5.239, +0.076] |
| Intel association | 3,133 | 56.420% | 74.788% | 36.464% | −2.467 [−6.450, +5.509] |
| RT gallery10 | 4,319 | 77.778% | 84.603% | 68.089% | Reference |
| RT listwise | 4,369 | 78.678% | 93.931% | 64.828% | +0.900 [−4.105, +5.941] |
| RT association | 4,715 | 84.909% | 92.653% | 73.298% | +7.131 [+1.605, +13.875] |

Intact requires a correct first choice throughout a complete labelled
ten-report window. There are 4,876 overlapping windows. The primary result
failed the predeclared positive-delta requirement. Five starts improved,
16 declined and six tied. Both recordings declined individually, from
49.512% to 46.321% on 006 and from 67.532% to 65.351% on 007.
RT association is a **secondary** result from the same held-out clips.
It was identified after seeing several methods. Its interval has no
correction for choosing among them.

The Intel measurement ceiling was 4,390/5,553. The RT overlay raised it
to 5,484/5,553. Of 1,097 newly measurable seconds, the same gallery found
934 correct first choices. Changing only the report input raised the
gallery by 18.891 points. Some gains are box alignment. During a
239-second Intel listwise run of unmatched boxes, the median IoU was 0.425.
On precisely those ticks RT listwise returned 239 correct boxes. But in
a separate RT gallery run the target was measurable for all 134 seconds
spent following a rival. RT association returned 133 correct and one
unknown on that interval. These are different failure mechanisms.

## What actually gets returned

The learned balanced decision maximizes first-choice F1 on 020. The
historical gallery retains its own policy. Coverage is returned boxes
divided by **6,093 elapsed seconds**. Wrong includes both a labelled
different person (rival) and a box assigned to no label. A rival can
be returned even when the target has no label. Longest is the number
of consecutive accepted seconds on the same different individual.

| Policy in 006/007 | Claims | Coverage | Correct | Wrong | Rival | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel gallery10 | 3,953 | 64.878% | 2,926 | 1,027 | 78 | 8 |
| Intel listwise | 4,089 | 67.110% | 2,927 | 1,162 | 85 | 5 |
| RT gallery10 | 4,634 | 76.054% | 4,147 | 487 | 282 | 134 |
| RT association | 4,590 | 75.332% | 4,443 | 147 | 3 | 1 |

At the same 4,634 claims from the RT gallery, RT association made 4,472
correct claims with seven rival seconds. When each start retains the
RT gallery's own count, this becomes 4,421 correct and 16 rival seconds.
The following **cross-input** comparison uses the Intel gallery's 3,953
claims for every row, either pooled or allocated per start as in that
gallery. Each cell gives correct / rival / longest. Equal-count policies
use retrospective ranks and cannot be deployed as fixed thresholds.

| Inputs and method | Same total | Same count per start |
| --- | ---: | ---: |
| Intel gallery10 | 2,926 / 78 / 8 | 2,926 / 78 / 8 |
| Intel listwise | 2,891 / 79 / 4 | 2,874 / 105 / 16 |
| RT gallery10 | 3,630 / 249 / 134 | 3,751 / 32 / 12 |
| RT association | 3,905 / 0 / 0 | 3,792 / 13 / 3 |

## What topology contributes

The [graph](association.md) uses evidence from paired observations,
time lag and position in the verified site layout. The [endpoint
model](handoffs.md) uses a separate fitted route prior. The learned graph allows
unexpected travel and missing observations. In the next-view diagnostic
the evaluator already knows a departure and a later return occurred. On
025/026, adding position raised next-camera accuracy from 39.1% for
camera pairs to 73.0% over 230 events. In 006/007 only two of the 13
events went to disjoint views. The remaining 11 followed a gap and
returned to a shared view. Position got 7/13 right, pairs 9/13.

The matched search ablation leaves crops and local tracks alone. Percentages
are raw top-1 on the original separate-date starts. The generic graph
keeps appearance and motion. Shuffling applies the predeclared seed-77
derangement to lookups alone.

| Ranking | Real routes | Generic | Shuffled |
| --- | ---: | ---: | ---: |
| Intel gallery10 | 58.887% | 58.851% | — |
| Intel listwise | 56.222% | 55.826% | 54.241% |
| RT listwise | 78.678% | 78.516% | 76.607% |
| RT association | 84.909% | 84.927% | 84.621% |

The learned topology added 0.396 points to Intel listwise. For RT
association the difference was −0.018 points [−0.153, +0.151].
These clips give little evidence about a site with frequent real
handoffs. Neither a hard route ban nor a fixed restart time is supported.

## Missing observations and wrong identities

Walk in each direction from each seed. For an ordinary return, begin at
the first label after at least two blank reports. For an error, begin
one tick after the start of an accepted rival run. Keep only complete
five-report windows. Each cell below gives **raw first-choice hits /
accepted hits / eligible episodes**. Simultaneous hits in one episode
count once. The common error windows follow the gallery of that detector.

| Method | Ordinary return | On gallery errors | On own errors |
| --- | ---: | ---: | ---: |
| Intel gallery10 | 14 / 9 / 18 | 22 / 21 / 46 | 22 / 21 / 46 |
| Intel listwise | 13 / 11 / 18 | 24 / 23 / 46 | 35 / 35 / 54 |
| RT gallery10 | 11 / 11 / 18 | 0 / 0 / 12 | 0 / 0 / 12 |
| RT association | 13 / 11 / 18 | 5 / 2 / 12 | 0 / 0 / 2 |

The target had a label again in 40/46 Intel and 10/12 RT gallery error
windows. A matching proposal existed in 35 and 10, respectively. The
gallery put the correct target in its top five in 34/46 and 3/12.
RT association had a top-five candidate in both of its own errors and
made no claim in either follow-up. That is no recovery. Its natural gap
windows contained 46 claims, one wrong and zero rivals. The handover's
85.2% ordinary rate over 182 and 1/15 first-choice corrections (8/15
top-five) used successful detector clicks on another panel. Keep those
separate from the [local rough-start reproduction](reproduction.md).

For 44 usable author-defined interruptions on 006/007, RT association
found a correct first choice in 36 windows and accepted one in 21. In only four interruptions
did all other cameras lack a target label for the entire gap. In an imposed 20-second outage
of all measurements, 33 crossings had complete follow-up. A label and
a proposal appeared in 31. RT association recovered 29 raw, 24 accepted
and 23 with two consecutive accepted hits. Removing its route cues gave
29 raw and 25 accepted. The episodes use real measurements, with the
outages imposed for diagnosis. Whole-clip evidence remains available.

## Transfer and unfinished problems

| Seven-view starts | Labelled seconds | Intel gallery | Intel listwise | RT gallery | RT association |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical 025/026, 48 | 10,932 | 63.977% | 72.265% | 72.484% | 79.190% |
| Stress 024, 24 | 11,346 | 51.040% | 51.710% | 71.964% | 79.191% |
| Same-day holdout 001/002, 54 | 6,376 | 65.950% | 63.723% | 82.952% | 87.673% |
| Separate date 006/007, 27 | 5,553 | 58.887% | 56.222% | 77.778% | 84.909% |

* **Different starting views change the conclusion.** The [expanded
  starts](source-views.md) are a separate sample. With 81 starts in
  006/007, RT gallery got 79.526%, RT association 82.444% and RT listwise
  82.432%. Association's advantage over listwise was just two ticks in
  16,069. The comparison with association is post hoc. A 201-second RT
  listwise rival run passed **every** strict decision. On the same interval
  association returned zero correct, 94 rivals, four unmatched boxes and
  103 unknowns.
* **Long wrong claims persist.** Among 150 expanded stress starts, RT
  association got 69.559% versus 69.720% for RT gallery. At 45,541 claims
  allocated per start as in the gallery it returned 36,537 correct and
  6,463 rival boxes, versus 37,450 and 4,375. One 281-second rival run had
  a valid target available throughout. In contrast, the 307-second RT
  listwise rival run had no target labels. The [competing-source study](competition.md)
  rechecked these failures on seen data only. It made no correct returns
  on the 281-second interval and returned 280 rival boxes. The unchanged
  gallery returned 173 correct boxes on exactly those ticks.
* **Retrospective recovery can use future information.** On 2,819 common
  labelled seconds after selection, the prefix-only ranker scored 46.790%
  on Intel and 73.430% on RT. The forward filter scored 48.847% and
  70.451%. Truncation reproduced earlier rankings on 1,300 post-selection
  ticks per detector. The replay has no live ingest or latency guarantee.
* **Other interventions were mixed.** The [alternative descriptor](appearance.md),
  [soft local continuation](continuity.md), [simultaneous sources](simultaneous.md),
  [next-observation model](next-observation.md) and [simulated second
  confirmation](review-study.md) expose distinct tradeoffs. None resolves
  open-set recovery after a wrong choice. Neither an unmatched box nor
  missing labels establish physical absence.

A credible next test needs independently consented longer recordings,
separate dates and people, genuine exits and nonreturns, dropped-frame and
clock checks, representative user selections and a declared cost for
returning the wrong person. Keep the present study frozen. The same clips
cannot provide a fresh confirmation.

[Reproduction commands](replicate-study.md) · [Evidence tables](../benchmarks/results/study/)
· [One-box CLI](search.md) · [Research and licences](research.md)
