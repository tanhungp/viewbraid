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
