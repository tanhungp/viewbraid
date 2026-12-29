# Additional experiment on unreliable local tracks

This experiment was specified after examining development, historical and
same-day results and **before** reading any 006 or 007 query outcome. The
[primary decision](decision.md) remains unchanged. No new winner will be
substituted. The narrow question is whether a soft estimate of continued
identity within each camera improves a fixed cross-camera retrieval model.

The listwise ranker averages appearances over an entire local track. On
020, of 5,070 boxes matched to labels, 2,004 belonged to a local track with
at least two different labelled identities. A single majority identity per
track would disagree with 533 labels. On 026 the counts were 2,384, 992 and
252 respectively. These are assignments at report ticks, and occasional
label changes can also arise from the detector or the IoU matching rule.
The [23-second error analysis](simultaneous.md) motivated revisiting this
assumption.

[Specker et al.](https://openaccess.thecvf.com/content/CVPR2022W/AICity/papers/Specker_Improving_Multi-Target_Multi-Camera_Tracking_by_Track_Refinement_and_Completion_CVPRW_2022_paper.pdf)
and [Sun et al.](https://openaccess.thecvf.com/content/ACCV2024W/MLCSA2024/papers/Sun_GTA_Global_Tracklet_Association_for_Multi-Object_Tracking_in_Sports_ACCVW_2024_paper.pdf)
split mixed local tracks. Here evidence can fall off gradually without a
decision to cut. No code or weights from these papers are required.

## Fixed design

* Use seven cameras and the two pre-existing proposal sets independently.
  Fit on 000 and 004 only. Compare **survival** to the original listwise
  score. Retain gallery10 for context. Include constant survival fitted to
  the same adjacent pairs, and observation-only pooling (zero continuation).
* Among chronologically successive report boxes with the same motion token,
  train a standardized logistic regression on the existing edge features,
  without route fields. Drop same-token and same-camera indicators, and
  same-token pooled cosine values. Their theoretical values are constant.
  Inspection of the first training fit showed that standardization amplified
  floating-point noise in these cosines. Exclude training pairs when either
  box is unmatched.
  Estimate the penalty on a logarithmic grid by leaving out each training
  recording in turn. No identities or labels enter inference.
* For a pair of observations in one local track, weight the other observation
  by the product of all intervening continuation probabilities. Count the
  current observation once. Two linear scans give the expected sum of
  features under independent link survival. This assumption ignores
  correlated errors and rejoining after a switch. It is not a calibrated
  probability that two distant detections match.
* Normalize the resulting local vectors. Attach a seed softly by IoU at
  its sampled motion tick, using the local vector at the closest report
  in each supported token. Average tied reports. Keep the remaining ranking
  coefficients, graph edges, remote neighborhood recipe and eligibility
  unchanged. The temporal graph can still carry evidence from an
  overextended motion token. Calibrate each return policy on 020 only.
* Compare raw first-choice accuracy, intact ten-tick windows, matched
  returns, accepted rival duration and the historical failure on real
  measurements. Add out-of-fit loss on consecutive labelled pairs. Keep
  006 and 007 unopened until the comparison is implemented and frozen.
  This exploratory check cannot replace the preselected primary test.
