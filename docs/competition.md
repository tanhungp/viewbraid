# Does another person in the source view explain the match?

## Prior evidence and scope

This is an exploratory follow-up. The reference scores on all sessions
are already known. The [primary decision](decision.md) stands. All new
estimation uses only 000 and 004. Calibrate on 020. Evaluate on the
**previously seen** 025/026 and 024 sessions, separately for Intel and RT,
with both original and expanded starts. Do not access 001, 002, 006 or
007 for this comparison.

The worst RT association error among the 150 expanded starts on 024
was a 281-second run on one other participant. The selected participant
was measurable on all 281 ticks. The other participant was also
labelled at the clicked frame in that view. The gallery made 173 correct
returns over the corresponding interval. In contrast, the worst
listwise error lasted 307 seconds with no target label anywhere and no
other labelled participant in the original source view. A viewer cannot
infer physical absence from missing labels. A competition model should
have more information in the first case. A model with an explicit
no-match option might also help in the second.

## Proposed calculation

Treat the selected crop as a query and every measurement in its camera
at the nearest report as a potential alternative query. These boxes can
overlap the target. They can be duplicates or background. Retain them
all. Their overlaps with and visual similarities to the selection are
features. At the source the click always uses its actual frame. No
reference identity or source label informs the prediction.

For each **destination camera and second**, each source has a distribution
over the visible boxes and one extra outcome of no match. An empty view
automatically assigns all probability to no match. The same person may
appear in two cameras. The competition takes place within each camera
separately. Use the existing diffusion features, camera relation and
source reliability. Fit the conditional logit with a unit outside
weight, using the same out-of-recording graph construction, training
queries and ridge strength of 10 as the original listwise recipe. Each
row has at most one true destination after one-to-one reference matching.
Unmatched source measurements and measurements of the selected participant
in the source view have no **additional** participant to recover. Only
the training objective uses these labels. Empty observations do not
establish actual absence.

To isolate competition, let the other source rows compete for destination
boxes, with each box assigned at most once. Use probability mass over
partial matchings, including no assignment for every row. For candidate
j, the ratio between the total weight of assignments leaving j free and
the total weight of all assignments is the probability that j is free.
Multiplying the selected row's odds for j by this probability gives its
marginal after normalizing over j and the outside option. The identity
follows by partitioning assignments according to the selected row.
Approximate the other rows' occupancy probabilities by sum-product
messages. Check against exact small examples. Report the iteration and
convergence diagnostics. This is a soft comparison. The algorithm can
still choose a contested measurement.

[Williams and Lau](https://arxiv.org/abs/1209.6299) develop efficient
association marginals by belief propagation. We use their single-view
message equations with learned appearance and graph odds and recompute
the selected row from the remaining assignment problem.
[Yan et al.](https://openaccess.thecvf.com/content_CVPR_2019/papers/Yan_Learning_Context_Graph_for_Person_Search_CVPR_2019_paper.pdf)
learn to use people around a query and gallery candidate as context.
Here they provide explicit alternative explanations for a detection.
These publications serve as design references. No code or weights from
these methods are incorporated.

## Comparisons specified before fitting

* Compare `competition` and `independent` with identical logits and
  matches. Only the former accounts for occupancy by the other rows.
  Apply the same availability factor to the odds of the original
  listwise score as a second, isolated comparison (`listwise_competition`).
  When no source measurements exist it recovers the original listwise
  order. Reconstruct the same comparisons with the learned route terms
  removed (`competition_generic`), keeping the competition policy.
* Use frozen gallery10 and listwise scores as benchmarks. Keep every
  start, original seed exclusion, per-camera IoU match and decision
  procedure. Evaluate ranking, intact windows, ordinary and mistake
  recovery, accepted exposure, common gallery return volume and volume
  per query. Include the two identified intervals on RT 024 regardless
  of the outcome. Separately report unlabelled-time claims, duration
  following one rival and the number of matched sources other than the
  target at the nearest report, which may differ from the click frame.
* An advantage from **competition** requires a gain over its independent
  version on both seen panels with no increase in rival exposure at
  matched volume. A candidate for future testing should also beat the
  frozen listwise reference in top-1 and intact windows while reducing
  rival exposure. A gain on only one interval or from withholding more
  claims is insufficient. These are repeated comparisons on the same
  short recordings. No algorithm is promoted to a default.

## Measured effects

The entries give raw **top-1 percent / rival seconds** when each method
can return exactly as many boxes as the gallery on the same panel.
Independent and competing use the same logits. Adjusted multiplies
the original listwise odds by the probability that each box is free. Each set of
starts is its own comparison. RT changes the measured report boxes.

| Input | Sessions | Starts | Returns | Independent | Competing | Listwise | Adjusted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel | 020 | 39 | 11,257 | 60.004 / 1,281 | 61.223 / 1,248 | 64.070 / 948 | 64.588 / 932 |
| Intel | 025/026 | 48 | 5,539 | 71.753 / 153 | 71.926 / 120 | 72.265 / 180 | 72.393 / 171 |
| Intel | 025/026 | 309 | 37,835 | 75.118 / 1,202 | 75.219 / 1,029 | 75.279 / 575 | 75.335 / 478 |
| Intel | 024 | 24 | 7,017 | 55.332 / 207 | 55.702 / 183 | 51.710 / 36 | 52.247 / 37 |
| Intel | 024 | 150 | 46,672 | 50.698 / 7,608 | 50.619 / 7,379 | 49.431 / 7,054 | 49.372 / 7,083 |
| RT | 020 | 39 | 11,354 | 72.363 / 1,113 | 75.160 / 905 | 73.896 / 1,008 | 76.577 / 779 |
| RT | 025/026 | 48 | 5,145 | 84.038 / 152 | 84.623 / 8 | 84.623 / 182 | 85.574 / 52 |
| RT | 025/026 | 309 | 34,845 | 85.931 / 631 | 85.860 / 216 | 85.923 / 641 | 86.001 / 210 |
| RT | 024 | 24 | 7,075 | 79.605 / 30 | 80.583 / 27 | 78.944 / 18 | 79.526 / 20 |
| RT | 024 | 150 | 45,541 | 71.570 / 5,278 | 71.146 / 5,069 | 71.120 / 4,695 | 70.714 / 4,506 |

Across both detector runs, 749 of 1,062 non-development starts had at least
one additional matched participant in the nearest source view, for 1,606 such
measurements. The same requests count once per detector. Every fit used
the unmodified recordings 000 and 004 and calibrated return decisions
on 020. Of 2,280 solver calls across actual and generic graphs, 2,280
reached the 0.000001 message tolerance. The longest used 29 updates
and the largest final absolute message change was 9.99e-07. A small
residual verifies numerical convergence. It does not guarantee exact
marginals on cyclic graphs or well-calibrated identity probabilities.

The original 48 and 24 starts favored competition over independent
predictions on both detectors for raw top-1 and matched rival exposure.
The conclusion failed on broader starts. In expanded Intel 024, top-1
fell from 50.698% to 50.619%. In expanded RT 025/026 it fell from
85.931% to 85.860%. Applying the same discount to listwise reduced
equal-volume RT historical rival seconds from 641 to 210 on 309 starts,
but intact ten-second windows slipped from 61.456% to 61.355%.

## The two previously identified intervals

On expanded RT 024, the original association error lasted 281 seconds
with eligible proposals throughout. The original listwise error lasted
307 with no target labels. Both intervals are evaluated without moving
their boundaries. Decisions below use each method’s balanced policy.
The gallery keeps its original threshold. Learned methods use 020.

| Reference span | Method | Raw top-1 | Accepted correct | Rival | Unmatched | Unknown |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 281 s | gallery10 | 204 | 173 | 1 | 33 | 74 |
| 281 s | association | 0 | 0 | 281 | 0 | 0 |
| 281 s | listwise | 0 | 0 | 281 | 0 | 0 |
| 281 s | independent | 0 | 0 | 281 | 0 | 0 |
| 281 s | competition | 0 | 0 | 280 | 1 | 0 |
| 281 s | listwise_competition | 0 | 0 | 270 | 11 | 0 |
| 307 s | gallery10 | 0 | 0 | 0 | 0 | 307 |
| 307 s | association | 0 | 0 | 197 | 0 | 110 |
| 307 s | listwise | 0 | 0 | 307 | 0 | 0 |
| 307 s | independent | 0 | 0 | 305 | 1 | 1 |
| 307 s | competition | 0 | 0 | 306 | 1 | 0 |
| 307 s | listwise_competition | 0 | 0 | 307 | 0 | 0 |

The comparison is retrospective and diagnostic. Only the original
gallery, listwise and stacked association methods in this table are
part of the one-box CLI. See the [main findings](results.md) for the
predeclared decision and the independent limits of these recordings.
