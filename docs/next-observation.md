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
