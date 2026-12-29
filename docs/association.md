# Recovering the selected person

The algorithm ranks eligible measured boxes and estimates whether the first
choice can be returned. No connected component is declared to be a person.
An unobserved location can carry probability mass without becoming a box.

## Interpreting the site

The [CHIRLA paper, pages 3–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12852133/pdf/#page=3)
confirms the seven camera placements and five room connections used by
the handover. Cameras 2 and 3 share a room, as do 5 and 6. There is a door
from the small office to the second lab, a door between labs two and three,
and a corridor to each of the three labs. An edge in this layout says little
about the probability or timing of a handoff. Recording starts were coordinated
over independent ROS nodes. A common frame rate and a disabled capture buffer
do not bound physical skew. Subjects were asked to move around. Transit rates
could change under a different activity pattern.

The benchmark's camera numbers, resolution, 30 fps convention, track tokens
and reference layout belong to this dataset. The methods have been tested at
one site only. A second site would need its own timing validation, topology,
appearance validation, missingness assessment and calibrated models.

## Local evidence

The algorithm keeps the source appearance immutable. A rough rectangle
can overlap several detections at the nearest motion tick. Their IoUs,
divided by the larger of one and the sum of those IoUs, give soft support
to the corresponding local tracks. With no attachment the query still
works. Individual detections and pooled features remain available. This
acknowledges that local tracks can switch identity.

The edge classifier learns whether two annotated measurements match. It
sees unordered pairs up to nine seconds apart, including simultaneous views.
The limit matches the released edge horizon. Its inputs include relative time,
appearance, overlap, displacement in a common camera, local linkage and
room distance. The training set includes positive pairs, confusing negatives
and easy negatives. Unassigned detections have no known identity and are
excluded from the pair classification loss.

The spatial model counts co-occurrences on the training frames by ordered
camera pair, integer lag, and 6 by 6 source and destination cells. Each cell has
a count for the same identity and a count for all possible identities.
Gaussian smoothing is followed by shrinkage toward the camera pair, room
distance and overall lag. The log odds in excess of the distance model are
added to the edge score. A camera pair with little data can inherit evidence.
This is correspondence evidence, not a calibrated travel-time density.

For each destination camera and second a proposed link with odds w receives
weight w divided by one plus the sum of competing odds. The extra unit leaves
a no-match alternative. The geometric mean of the two directions gives a
symmetric affinity. Row normalization caps the outgoing mass at one. Different
cameras can each contribute support. We do not solve a global one-to-one
assignment of all people.

## Long-range retrieval

[Iscen et al.](https://openaccess.thecvf.com/content_cvpr_2017/papers/Iscen_Efficient_Diffusion_on_CVPR_2017_paper.pdf)
diffuse retrieval evidence over a neighborhood graph.
[Zhang et al.](https://arxiv.org/abs/2012.07620) interpret reranking through
message passing. [Graph convolution for video](https://arxiv.org/abs/2306.08792)
also studies tracklet representations. The present implementation borrows
these ideas and couples them with the local correspondence model. It does
not reproduce any of those implementations or claim their reported scores.

Center the appearance embeddings by the unlabelled clip mean. Normalize
each centered vector, average per local track, normalize that average, and
normalize the sum of the observation and its track vector. A second graph
uses the closest 128 other-track observations from any time in the recording.
Each weight is proportional to the exponential of 12 times cosine similarity,
divided by the square root of the destination track length. Normalize by row.
An isolated observation retains its own representation. The neighborhood
size and inverse temperature are retrospective retrieval hyperparameters
explored on seen recordings. Neither gates a route or an output.

Update every vector by adding its neighbors' weighted vectors and normalizing.
Apply the appearance, temporal, then appearance graph. At each stage update
an auxiliary query by adding the softmax-weighted mean of the new vectors,
then normalize. Every query starts fresh. Temporary updates cannot alter
another search. The direct view and original seed remain separate.

The fixed diffusion control averages final cosine and local neighbor support.
The listwise model fits the individual cue weights using the other training
recording to produce every learned input. It gives each report with a
correct detection unit mass, shared equally among all correct cameras.
The loss is cross-entropy over competing boxes at that report, with an L2
penalty. A soft negative cue comes from boxes colocated in time and camera
with high-scoring hypotheses. Cases with no match still enter a separate
monotone score scaling and the policy calibration. They count as misses
if the subject was labelled.

These updates use the complete recording. Exact nearest neighbors require
quadratic similarity work. The implementation processes blocks, retains
sparse edges and shares the index between queries. Multi-hour scalability
remains untested.

## Other hypotheses

* The stacked association classifier uses cross-fitted local, simultaneous,
  multi-step and leave-one-track-out gallery evidence. Its visual extension
  uses the [additional descriptor](appearance.md).
* A [linear-chain conditional random field](https://www.cs.columbia.edu/~jebara/6772/papers/crf.pdf)
  has one outside state, optional latent camera states and all measured
  boxes. The training likelihood sums over every compatible view of a
  labelled person and all compatible missing states otherwise. A seed
  anchors a hidden state at a time excluded from scoring. Exact scaled
  forward and backward messages produce the marginal scores. Tests compare
  partitions to enumerated paths and gradients to finite differences.
  The trajectory variant replaces the basic appearance terms with the same
  cross-fitted diffusion evidence as the ranker.
* The separate reliability experiment estimates assignment to any reference
  box and identity conditional on assignment. The product can penalize a
  correct appearance that is badly localized. A strong penalty can also
  displace a correct but difficult detection.

There is no free second sighting in any of these methods. Each reported
location must be an actual measurement. The final decision calibration is
separate from the ranking model. See the [study plan](study-plan.md).
