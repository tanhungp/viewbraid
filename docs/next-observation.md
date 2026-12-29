# Can a handoff join a track already in progress?

The initial [partial assignment](handoffs.md) connects fragment ends
to fresh starts. It cannot link to an ongoing track even if the same
participant reappears there one report later. In the original historical
seven-camera recordings, 601 Intel endpoints had a later measurement but
only 309 had a new fragment starting at the next sighting. A new fragment
is a property of the local tracker. It need not coincide with a person's
arrival. The same limitation was visible on the primary date.

## Fixed follow-up

This is **exploratory**. The earlier results have been inspected. Do not
reopen 001, 002, 006 or 007 for new model fitting, selection or evaluation.
Fit on 000 and 004, set decision operating points on 020, and evaluate
the historical 025/026 and stress 024 recordings separately. Use seven
cameras and both previously indexed detector sets. Preserve the original
query protocol, inputs, one-to-one label matching and primary decision.

For each measured last report of a local fragment, allow **any later
measured box** to be the next observation. Give every later report a
multinomial distribution over its candidates and waiting another second.
Its conditional logits use lag, same-camera geometry, appearance of the
two boxes and local tracks, measurement quality, fragment age and the
[learned route features](handoffs.md). A report with no boxes extends
the waiting time with probability one. Multiplying the successive waiting
probabilities turns the conditional scores into a distribution over the
first return and no return by the end of the clip. No elapsed time is a
hard cutoff. Two simultaneous cameras can provide equivalent answers.

For fitting, use endpoints matched to a label. The grader determines the
first later reporting instant with a measured match to the same identity.
Use the log likelihood of waiting at each earlier tick, then cross-entropy
for the measured event with unit target mass shared across correct boxes.
If the clip ends first, use the waiting terms alone. Unmatched sources
are ambiguous and excluded from this loss. Keep the fixed unit ridge
penalty of the earlier fragment model. Cross-fit the route cues by training
recording, then use the existing frozen seven-view forecasts at inference.
No identity, target label, future return time or manually drawn door is
an input to the predictor.

## Comparisons recorded before fitting

* Compare all later observations with restricting the **same fitted
  logits** to new fragment starts at inference. Recompute the waiting
  distribution under that restriction. Count raw first and top-five
  successes over **every endpoint with a later match**, charging failures
  for unrepresentable links. Separate ends that had a fresh candidate,
  ends that did not, gaps of at least two report ticks without a match,
  and returns with no correct box in the exit camera. A later box for
  the same subject after the first eligible tick does not earn link credit.
* Refit without the distance and location terms. Also run the seed-77
  camera-key permutation with the real coefficients. These are changes to
  the new endpoint model only. Compare will-return probability to observed
  availability and count the maximum-mass choice including no return.
  Report any choice from an ungraded source separately. Do not call an
  unlabelled interval a confirmed physical absence.
* Pool the new probability mass by destination track. Each destination
  must end later than the source, so forward and reverse path sums are
  still acyclic when sorted by **end time**. Multiple source views can
  feed one destination. Reuse the original listwise model, remote
  neighborhoods, short-range graph, seed and query-level decision
  policy procedure. Compare to unmodified listwise and the earlier
  endpoint matcher. Keep the same primary reporting metrics, including
  equal-budget rival exposure. No fitted scoring method becomes the
  default based on these already inspected recordings.
* A higher exact-successor score supports the representation change only.
  A useful retrieval change also needs higher top-1 and ten-second
  continuity without more rival seconds at the same number of returns.
  State clearly where the two conclusions disagree.

## Scope and precedents

This is retrospective. Endpoints, observed candidate sets and pooled local
features can use the full recording. It does not predict a departure before
it happens. The time factorization follows the discrete hazard approach
of [Singer and Willett](https://doi.org/10.3102/10769986018002155).
[Styles et al.](https://arxiv.org/abs/2005.00282) study multi-camera
trajectory forecasting and [Zhang et al.](https://arxiv.org/abs/2204.12900)
study cross-camera trajectories for retrieval. This experiment ranks
actual later measurements across overlapping cameras, with competing
measurements and the end of observation explicit. The implementation uses
the existing verified inputs and independent numerical code.

## Diagnosing the cost of passing evidence down a chain

The first fit exposed two problems. In the historical Intel data the
new model ranked 481 of 601 true next observations first, versus 265
with the same scores limited to starts. For gaps with two or more missing
reports the direction reversed, 59 versus 68 of 102. Overall listwise
retrieval fell from 72.265% to 71.487%. Also, the algorithm preferred a
link to waiting through the end for 358 of 377 source endpoints that
could not be matched to any label. Those links lack a verified source.
The analogous development count with RT was 1,185 out of 1,195. The
initial hazard model describes **labelled** sources.

This motivates a separate two-by-two diagnostic. Keep all of the above
parameters fixed. Compare the existing sum over all paths with adding only
direct incoming and outgoing evidence to each track. In each case try
multiplying the outgoing probabilities by the existing measurement model's
estimate that the source endpoint can be matched to a label. Preserve the
lost mass as uncertainty. No candidate is deleted and no target label enters
inference. These changes affect the representation used by retrieval,
not the reported first-return ranks. Estimate output operating points on
020 for each new score. Run on the same previously seen sessions. Keep
the original comparisons in full. A shorter propagation horizon or source
weighting would be useful only if the retrieval tradeoff improves.

The additional rows are named `arrival_local` (direct edges),
`arrival_weighted` (all paths with source weighting) and
`arrival_local_weighted` (both). Report probability assigned to
source validity separately for matched and unmatched endpoints.
A box that cannot be labelled can still be a real person.

## Observed results

Every numerator below is a first-choice hit at the **exact** next
measured instant. The denominator includes every labelled end with a
later match, even if there was no fresh track to join. The gap subset
requires at least two intervening ticks with no measured match. Counts
within a recording share people, times and cameras.

| Inputs and recordings | Starts alone | Any box | No route terms | Permuted | Gap, starts | Gap, any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel 025/026 | 265/601 | 481/601 | 474/601 | 472/601 | 68/102 | 59/102 |
| Intel 024 | 133/318 | 229/318 | 229/318 | 227/318 | 23/40 | 17/40 |
| RT 025/026 | 338/876 | 671/876 | 647/876 | 652/876 | 24/62 | 11/62 |
| RT 024 | 216/637 | 470/637 | 459/637 | 450/637 | 10/22 | 7/22 |

Ongoing tracks explain most of the gain in local link accuracy. For
example, 231 of the 292 historical Intel cases with no new fragment
became first-choice hits. Among the other 309, first-choice hits fell
from 265 to 250. A broader choice especially hurts after a gap. A
competing person can absorb much of the projected probability of return
before the correct box is available. Only 6/15, 2/6, 1/15 and 1/8 links
beyond nine seconds were first in the same row order.

The table below uses the full retrospective search, with all labelled
non-seed seconds in the denominator. Each cell gives **top-1 percent /
rival seconds at the gallery's number of claims**. A lower rival count
can coincide with a larger number of unassigned wrong boxes. Direct
uses only adjacent links. Weighted uses the measurement model. Both
uses direct links and weighting.

| Inputs and recordings | Claims | Listwise | All paths | Direct | Weighted | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel 025/026 | 5,539 | 72.265 / 180 | 71.487 / 64 | 72.210 / 213 | 71.753 / 122 | 72.869 / 179 |
| Intel 024 | 7,017 | 51.710 / 36 | 48.748 / 118 | 51.542 / 55 | 51.331 / 49 | 50.476 / 52 |
| RT 025/026 | 5,145 | 84.623 / 182 | 83.827 / 208 | 83.397 / 200 | 84.541 / 192 | 84.760 / 187 |
| RT 024 | 7,075 | 78.944 / 18 | 74.837 / 24 | 79.191 / 19 | 76.758 / 23 | 78.759 / 19 |

The extra validity estimate distinguished labelled from unmatched
endpoints. Its means for these groups were 0.835/0.273 and 0.789/0.237
for Intel, 0.777/0.180 and 0.725/0.199 for RT. This did not translate
into consistent gains. With both changes, historical Intel intact
windows increased from 38.426% to 39.956%, while historical RT declined
from 57.653% to 57.449%. None of the variants improved ranking,
continuity and wrong-person exposure together across recordings.
The [aggregate tables](../benchmarks/results/study/) retain the separate
first-return and search results including thresholds and error windows.
