# Decision before scoring the four new recordings

This note specifies the decision while the validation experiment with changed
proposals is still running. It supplements the [initial plan](study-plan.md).
The new recordings have undergone inventory checks and fixed indexing only.
The historical Apple replay and the development and historical panels have
been inspected. The experiment is intentionally a single-site study.

## One primary contrast

Use **listwise**, exactly as packaged with the Intel measurements in
`5c51298`, against the **frozen gallery10**. The selection, candidate set,
local motion sampler and measured-box grading are identical. Pool every
eligible seven-camera rough start in 006 and 007, denominator all labelled
non-seed query-seconds. A correct answer needs rank one at the same report
tick under one-to-one per-camera IoU 0.50 matching. The seed is excluded
even in a view that did not provide the click.

For the primary delta in percentage points, resample the benchmark participant
keys with replacement, including every query under the selected key in both
recordings. Use 10,000 draws, seed 5621, and percentile endpoints 0.025 and
0.975. Report the number of distinct keys and once-per-recording results.
If the pooled delta is nonpositive the primary hypothesis fails. A positive
point estimate whose interval includes zero is inconclusive. These resamples
describe sensitivity to the few sampled people, without identifying uncertainty
across dates, sites, camera installations or clothing changes.

This is a retrospective retrieval hypothesis. Any decrease in ten-second
continuity or ordinary five-tick recovery, or increase in rival seconds at
the same number of returned boxes, is a separate regression. Include both
the actual frozen operating points and the retrospective comparison that
sorts each method's scores to match the gallery's return count. Show the
per-query budget as well. Examine complete gallery-error windows and their
visible-again subset independently of a method's own mistakes. Raw top-k
uses an oracle for the list and gives no credit for abstaining. An unmatched
claim and a claim on another labelled individual are both wrong, with
different evidence about their cause.

## Selection rationale

The 020 seven-camera gallery, fixed diffusion and learned listwise ranker
achieved 60.406%, 63.355% and 64.070% top-1. The ranker also had the best
correct count of these three at the gallery budget on both 020 and 025/026.
Fixed diffusion had a higher raw average on the historical recordings.
The learned camera CRF, the second visual descriptor and a separate
measurement score did not consistently improve ordering. The last can still
help select which boxes to return.

The fragment matcher improved direct endpoint matching on development
but moved complete-query top-1 down on 020 and up on the historical panel.
The strongest exploratory alternative using simultaneous distractors lifted
020 to 64.875% and reduced the historical result from 72.265% to 70.884%.
Both remain diagnostic. There is no post-test switch to another winner.

## Secondary analyses

* Keep the four-camera restriction, the same-day holdout 001/002 and the
  seen recording 024 separate. Pair identical source boxes on the shared
  clock. Separate newly visible seconds from the seconds measured in
  both layouts. Reassign boxes at IoU 0.30 and 0.70 without reranking,
  refitting or changing return thresholds.
* Compare real, removed and permuted route cues in the original and learned
  graphs as applicable. Also compare assignment of consecutive local
  fragments with and without the extra endpoint cues. The latter isolates
  **only the added endpoint model**. Both retain the same underlying
  short-range graph. For four cameras the endpoint-only permutation maps
  [3, 4, 6, 7] to [7, 6, 4, 3]. The full layout retains the original seed-77
  derangement. Record how often an annotated successor can be represented
  as a new fragment at all.
* Compare the location-only next-camera forecast to marginal frequencies,
  distances, camera pairs, movement and timing. Here the evaluator supplies
  the last labelled box and knows a transition occurred. Count each
  physical label change once, regardless of the number of query starts.
  A timed variant additionally knows the interval until the return.
  Neither test determines that a departure happened.
* Evaluate the model using only prefix information on reports after
  selection against the frozen forward filter and the same later ticks
  of retrospective methods. Compare the two proposal sets separately.
  Use the authors' interruption challenge as specified in the initial plan.
* Compare rough and exact source boxes at the same off-grid frame. The
  exact box uses annotation information to construct an optimistic
  comparison. Keep all other inputs unchanged. Separately remove all
  camera measurements during fixed five- and twenty-second intervals
  centered on the quarter, half and three-quarter marks in the shared
  clip. For each width remove all three intervals, skip starts inside
  them and rebuild all track and appearance features from the remaining
  observations. Compare the first five report ticks on the opposite
  side of the nearest interruption in each direction against the same
  ticks of the complete index. Keep real labels, all cameras and policy
  cutoffs unchanged. These controlled outages are secondary perturbations
  of actual video measurements.
* RT-DETRv2 at the reporting instants is an independent input intervention.
  No primary comparison can gain credit for changing the detector. The
  scoring pipeline is fit again on 000/004 and calibrated on 020 separately.
  Interpret a matched budget **within** each detector first. For cross-input
  diagnostics also compare a common absolute number of returns.

All secondary analyses are descriptive. They are correlated and exploratory.
A list of many variants does not increase the number of independent test dates.
