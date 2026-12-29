# Study plan before accessing the new test results

## Question

Can one rough box recover the same subject before and after unobserved intervals
in synchronized video? The answer at a report instant may be a measured box or
unknown. A ranked list is a separate output. Other people are distractors.
Simultaneous views can provide evidence for one identity. The task does not
assign permanent IDs to everyone in the scene.

The original gallery uses short local tracks and a hand-weighted graph, then
refreshes its own reference from high-scoring matches. A single error can turn
into persistent support for a distractor. My hypothesis is that supervised
matching across locally consistent views, with evidence for *other* hypotheses
and for missing measurements, will improve continuity without relying on
hard camera gates, hand-marked doors or fixed update rules. Test the value of
topology separately. The model must be able to return to the seed after a gap.

## Split and provenance

The input list comes from the CHIRLA authors' pinned Science Data Bank V2 inventory.
The baseline snapshot uses recordings 000, 004, 020, 024, 025 and 026.
The four additional recordings below were absent from the released input and
reproduction manifests. They are reserved here **before** inspecting their
tracking results. Download, structural validation and fixed feature extraction
can happen before the model lock.

| Recordings | Use |
| --- | --- |
| 000, 004 | Fit correspondence, geometry, visibility and appearance models. Use recording-wise cross-fitting where one learned score becomes another model's input. |
| 020 | Development, operating points and calibration. The historical baseline trained its second stage on this recording. |
| 024, 025, 026 | Historical reproducibility and exploratory stress tests. These are seen data. Keep 024 separate. |
| 001, 002 | New recording holdout, same calendar day as 000. Appearance leakage across adjacent sessions is plausible. |
| 006, 007 | Primary new holdout from a date outside the six original recordings. The two clips are minutes apart on one day. |

The split is by recording, not chronology. Some identities may recur. Quantify overlap
and separate unseen-identity results if any exist. Do not pool repeated layouts or
treat camera views, adjacent clips, starts, overlapping windows or seconds as
independent participants. No broad claim about new sites, full shifts, or online use.
This is a custom retrospective benchmark and does not produce official CHIRLA scores.

## Comparison contract

* Use the released generator for rough off-grid boxes in the four reference
  cameras, retaining every valid start on the common clock. Paired seven-view
  evaluation is primary. Use the four-view restriction on the same starts as a
  real coverage stress test. Record exclusions due to stream lengths or missing
  labels. Keep the original exact and selectable protocols for replication.
* Compare frozen gallery10 and single-crop cosine on the **same re-extracted**
  inputs as every candidate method. Report published and local values together.
  Hold detector, descriptor, seconds, candidates and one-to-one IoU 0.50 matching
  fixed for the main comparison. Alternative detection or grading gets its own label.
* Report raw top-1 over all labelled non-seed seconds including detector misses,
  the ceiling and top-k. Include query and participant summaries, per-recording
  results, a paired participant resampling interval and paired wins/losses.
* Also measure ten-second continuity, return after at least two unlabelled
  seconds, camera changes, elapsed coverage, unlabelled claims, mistakes matching
  another participant, and the longest uninterrupted run on a single wrong
  identity. Distinguish a persistent rival from changing rivals and unmatched boxes.
  Count an unknown as a missed visible second. Never interpolate credit.
* Select decision thresholds on development only. Compare confidence at equal
  volume as a diagnostic, and show the tradeoff under fixed policies. Compare
  at least an appearance-only control, local pooling, temporal association and
  a topology ablation. Report failures and cases where the richer model loses.
* Freeze the selected method, fitting procedure, thresholds and metric definitions
  in Git before evaluating the new recordings. The test is a failure for the
  primary ranking hypothesis unless it improves pooled seven-view top-1 over
  gallery10 on 006 and 007. A drop in ten-second continuity, post-gap success,
  or an increase in rival errors at comparable coverage must be called out
  separately, even if the average goes up. Treat uncertainty spanning zero as
  inconclusive. A gain on a single site cannot establish production reliability.

## Data handling

Use only CHIRLA consented research data for this study. Keep real imagery, model
inputs, per-query timelines, features, labels and identity keys in ignored private
storage. Store aggregate summaries, numerical association parameters and file
digests only. The inference API receives an observation set and a timed rectangle,
never a label or participant number. Do not publish or relicense the repository.

## Matched route and recovery checks

For the released gallery, use precisely its generic cross-camera edge variant
in place of its topology branch, including the edge from the selection.
The motion tracker, candidate mask, restart horizon, original appearance,
refresh calculation, within-camera edges and policy remain fixed. For the learned
model also isolate camera-pair geometry and timing from generic appearance
and within-view motion. Keep the same session order, query set and report times.
Use whole recordings in every partition, with no frame-wise random split.
Report training sensitivity to a one-second offset on the single camera with
an earlier timestamp in 000. The primary alignment remains frame-relative.

Scan each side of a query independently. Score ordinary gaps starting at the
first label after at least two blank seconds. Score identity recovery on the
five samples **after** the first accepted rival in a run. Keep all complete
windows as well as the subset with at least one target label, and show whether
a matching detection was available. Use both shared gallery10 windows and
method-specific windows. Count coverage, wrong seconds, rival seconds,
unmatched seconds, abstentions and same-rival runs. Separate four-view gaps
with positive evidence in withheld cameras from globally unlabelled gaps.

The earlier motion report used successful detector clicks. Its seven-camera
gallery had 182 eligible natural returns with 85.2% raw recovery by five
seconds. After a wrong-person return it had 15 runs with full follow-up, of
which eight had a labelled target. The top five found the target in eight
runs and rank one in one. The later rough-box comparison uses a different
population and error eligibility rule. In the published gallery10 row, 171
of 213 natural returns and 17 of 65 visible-again mistake windows had a top-1
hit. Keep these protocols separate.

## Additional test using the authors' interruption endpoints

Before scoring held-out tracking, the source-file audit revealed that the
tracking CSVs list only a subset of the endpoints in the authors' V2 JSON.
The JSON also contains subsecond events. Preserve this distinction and
report actual durations, with a separate one-second-or-longer subset.

Freeze a supplementary seven-camera challenge on all 006/007 and 001/002
brief interruptions. Select the exact pre-gap box from the author file,
including cameras outside the four-camera seed protocol. Use the first
report at or after the labelled return, strictly after the excluded seed
second. Keep five consecutive reports on the shared clock. Account for
every exclusion. Count raw, selective and rival outcomes, including whether
the target has any labelled box or eligible measurement in the window.
Distinguish other-view visibility during the interruption and the authors'
multiple-person subset. Reuse the regular seven-camera decision thresholds
without recalibration. This is a different task from the rough-box panel.
It measures retrospective retrieval with a possibly very partial seed,
not official tracking accuracy or a live claim of five-second latency.

## Negative control and inference policy

A single ordered-camera derangement is fixed before assessing the new
models. Replace lookup IDs 1 through 7 by [5, 6, 7, 1, 4, 3, 2] respectively
(NumPy default_rng seed 77). This leaves crops, local tracks, time, same-view
relationships, model coefficients and all decision settings alone. A second
ablation removes the learned table and retains the known graph distance.
A third uses an edge model fitted on the same pairs without either cue.
It shares the same query scorer and final classifier. The released gallery
uses the exact generic branch of its own algorithm.

For learned rankings, estimate the probabilities of a correct winner,
another available match and no eligible measurement with a multinomial
regression on the 020 rough starts separately per layout. Its inputs summarize
the top scores, candidate count and total competing mass. Calibration cannot
change the order within a second. A candidate-free second is necessarily
unknown. Choose F1 and precision operating points on 020, preserving original
cutoffs for all inherited methods. A matched ablation uses the same policy as
its reference, including the fitted confidence coefficients. Precision on
020 is a calibration-set measurement, not a guarantee on another recording.

## Time-direction control

Separately score only report times strictly after the selection. Compare the
same non-refreshed, single-crop unary and graph under a forward filter and
the full backward smoothing pass. Use the original 004 appearance model and
000/004 geometry. The filter gets the selected frame, current measurements and
earlier reports only. Check prefix invariance by rebuilding a shorter graph
and its candidate width. Freeze both thresholds on 020 after-seed samples.
In this panel alone, compare those results to the regular retrospective
rankings on exactly the same later ticks. Measuring a causal replay does
not establish latency, sensor synchronization or a live deployment.

## Changed detector, reported separately

A development check on 020 camera 3 found 1,705 eligible assignments
out of 1,785 labels with RT-DETRv2, versus 1,374 with the original model.
There were 2,736 and 2,208 reports above the same confidence cutoff.
These are per-camera assignments before identity retrieval. The extra
candidates can hurt ranking.

Freeze a second, separately labelled comparison. Substitute the standard
COCO person class of RT-DETRv2 R18 at report instants, preserve the nine
intermediate motion frames, exact selections and embedding method. Keep
the released score floors, time sampling, slot ordering within the new
network, one-to-one IoU matching and shared clocks. Refit the learned
models on 000/004 and calibrate them on 020 with the changed detections.
Show the unmodified gallery on those same measurements. Give the original
panel priority for the main hypothesis, even if the secondary system wins.
Use 006/007 and 001/002 without test-day selection. Measure detector
availability, raw ranking, operating volume, continuity and recovery.
