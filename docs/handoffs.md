# What information does a camera route give?

A plausible next camera is useful when appearance is ambiguous. It does not tell
us that a person has left, that they have become visible again, or that an
available box belongs to them. The study separates three questions. Each has
its own denominator. See the [study plan](study-plan.md), [decision](decision.md)
and [retrieval model](association.md).

## 1. Where might the subject next appear, given a departure?

```sh
uv run --frozen mtmc handoff --layout seven --exit 6 553 186 633 622
```

The input is an observed camera and last rectangle in CHIRLA pixels. The
standalone forecast uses the location model. It needs no videos. The numbers
are specific to this installation. All destinations, including the source
itself, have finite logits. A returning subject can take an unobserved route.

For this isolated experiment only, assume the last labelled second is known
and another sighting will occur. Follow each participant's annotation sequence
once on the layout's shared clock. A transition is either an immediate move to
a disjoint set of cameras or a return after at least one blank tick, even to
the same view. The terminal sighting is censored. With multiple views at
departure, average the separate predictive distributions. With multiple
destinations, split target mass uniformly. A top-k list earns a hit if it
covers any target. A tie crossing the boundary receives its expected credit
under uniform tie breaking. This avoids rewarding a particular camera order.

A multinomial logistic model estimates destination logits. Begin with the
destination frequency term, then add distance classes, ordered camera-pair
biases and continuous box-center and log-size effects per pair. Additional
models have motion from the preceding report when available. Timed variants
also receive the logarithm of the true return lag and are retrospective
diagnostics. Models select an L2 penalty by mean log loss when each of the two
training recordings in turn is omitted. The direction reverses for the
entry-to-exit prediction used below.

The result measures **conditional** camera prediction. The evaluator can
observe a departure and see a future destination in the labels even when
the detector misses one or both. A live system does not have this information.
The ordinary-gap metric in the search experiment also requires at least two
blank seconds and five complete follow-up reports. These rates cannot be
compared as if they sampled the same events.

## 2. Can the next measured fragment be linked?

The input here is the set of local motion tracks. For each ordered pair of
fragments in which one ends before the other begins, score delay, motion,
overlap, reliability, crop and track appearance. No maximum lag is imposed.
Add the room distance and the mean of two log likelihood ratios, one for the
destination given the exit box, the other for the source given the entry
box. Each direction subtracts its own destination frequency model. These
features are cross-fitted by recording with a fixed unit ridge penalty.

The endpoint assignment P is a relaxed partial matching. Each row i has
unused mass aᵢ, each column j has unused mass bⱼ. The sum of a row plus
its unused mass is one, and analogously for columns. Maximize the linear
scores plus the sum of h(x) = x(1 − log x) over links and both sets of unused
masses. Stationarity gives

```text
P[i,j] = a[i] exp(score[i,j]) b[j]
a[i]   = 1 / (1 + sum_j exp(score[i,j]) b[j])
b[j]   = 1 / (1 + sum_i exp(score[i,j]) a[i])
```

Alternating updates solve the two marginal equations. The training gradient
with respect to link logits is the difference between this assignment and
the sparse target mass. A correct entry starts at the next instant with
a measured match for the same labelled subject. We divide ambiguous links
by the larger of the two relevant degrees so each marginal fits its budget.
When another camera is already tracking the subject there may be no new
fragment beginning there. Those later sightings count towards availability
but do not enter link top-1. Report all exits, exits with later evidence,
exits with a representable link and the selected links separately.

The implementation follows the principles of [entropy-regularized transport](https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html),
[partial matching with unassigned elements](https://arxiv.org/abs/1911.11763)
and [Fenchel–Young losses](https://proceedings.mlr.press/v89/blondel19a.html).
See also [trajectory exclusion](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Milan_Detection-_and_Trajectory-Level_2013_CVPR_paper.pdf).
These are mathematical references. This project implements its own objective,
gradient and solver. No model files or implementation from these works are used.

## 3. Does this improve the selected person's location?

The fragment graph is acyclic because edges go forward in time. Triangular
solves sum the appearance vectors along all forward and backward paths,
weighted by products of link masses. Count the starting track once. Use this
normalized vector in the existing pooling step and preserve the original
retrieval neighbors, short temporal graph, seed, candidate sets and scoring
weights. Paths cannot create a measured location during a gap. Parallel views
can still support each other through the original graph.

The generic fragment model is refit with both route fields removed. A second
perturbation changes only the lookup keys of the route features. Both variants
keep the original graph underneath. For the independent question of removing
topology from that original graph use the generic and permuted listwise
comparisons. A known building connection is a statistical cue. The small
sample cannot establish a physically impossible transition.

The endpoint solver uses dense pair matrices. The simple implementation is
appropriate to clips of a few minutes. It does not establish bounded latency
or memory over a shift. See `benchmarks/handoff.py`, `benchmarks/bridge.py`,
`benchmarks/transport.py` and `src/mtmc/bridge.py` for the exact contracts.
