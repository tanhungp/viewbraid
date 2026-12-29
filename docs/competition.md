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
