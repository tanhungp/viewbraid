# Search from one selected box

Use the [data notes](../data/README.md) and an indexed 10 Hz research cache.
The command reads the selected frame and measured boxes. No reference track,
annotation or identity key is an input to the scorer. The following example
uses the first rough query of the recorded 025 panel.

```sh
export MTMC_CACHE="$PWD/.local/cache"
./examples/retrieve.sh listwise .local/result.json
./examples/retrieve.sh prefix_listwise .local/after.json
./examples/retrieve.sh quality_listwise .local/cautious.json strict
```

For the strongest **secondary** candidate, first build the RT overlay for
025 as described in [replication](replicate-study.md). In the existing
research checkout the overlay already covers all ten sessions. Compare
the same rough rectangle using the two methods below.

```sh
MTMC_CACHE="$PWD/.local/rtdetr" MTMC_RUN="$PWD/.local/alt" \
  ./examples/retrieve.sh gallery10 .local/rt-gallery.json
MTMC_CACHE="$PWD/.local/rtdetr" MTMC_RUN="$PWD/.local/alt" \
  ./examples/retrieve.sh association .local/rt-association.json
```

Each file must be new. The command writes a private JSON document with one
entry per **report second**. The seed uses a 1-based source frame and pixel
coordinates in left, top, right, bottom order. A seed frame off the report
grid is still cropped exactly. Its nearest report is excluded.

* `returned` means the first suggestion cleared the selected operating point.
  Only this box counts as an accepted claim.
* `unknown` includes a lack of proposals and a decision to abstain. Alternative
  suggestions can still be present for review. They receive no claim credit.
* `before_selection` means this method does not reconstruct past observations.
  No confidence or candidate is offered at those times.
* The list has at most five measured boxes. Each suggestion has a ranking score.
  The separate `decision` probabilities refer to the first box being correct, a
  matching proposal existing elsewhere in the candidate set, or no proposal
  meeting the benchmark matching rule. Even the last event can occur in the
  presence of the selected person. These empirical forecasts can be miscalibrated
  on another recording. They do not measure identity certainty outside this task.

## Choosing a comparison

| Method | Evidence | Time support |
| --- | --- | --- |
| `gallery10` | Frozen historical search and reference refresh | Whole clip |
| `association` | Tree model with learned local links | Whole clip |
| `diffusion` | Fixed combination of graph scores | Whole clip |
| `listwise` | Learned ranking on the same graph features | Whole clip |
| `trajectory` | Latent camera and missing states, exact smoothing | Whole clip |
| `quality_diffusion`, `quality_listwise` | Same ranking, extra measurement-quality evidence in the return decision | Whole clip |
| `prefix_diffusion`, `prefix_listwise` | Directed graph with cumulative appearance, scoring only after selection | Through each report |

The prefix methods can use unlabelled history before selection. The reference
implementation replays an indexed clip in batch. It offers no live camera
ingest or real-time latency guarantee. Truncation checks rebuild local tracks
and every downstream stage after cutting the detections before a chosen time.
The comparison uses the same after-seed ticks for all methods.

`balanced` maximizes first-choice F1 on recording 020 for each new method.
`strict` chooses the most development claims at an empirical precision of at
least 90% with at least 30 claims. With no qualifying cutoff the method
abstains. Both use the calibration data for fitting, so the development
precision is optimistic. Some historical cutoffs have different provenance.
`--method all` preserves the six historical comparisons and their original
review behavior. Choose the newer models individually. The optional RT-DETRv2
overlay and the default Intel proposal set use separate parameter directories
under the package. A detector mismatch fails explicitly.

For example, to check a fitted model against the full private evaluation on
one start, run this from the source tree after generating the study outputs.

```sh
uv run --frozen python -m scripts.check_learned --run .local/study \
  --policy .local/policies --prefix .local/prefix --quality .local/quality \
  --output .local/cli-check --layout seven
```

The checker invokes the installed binary, confirms each seed and frame, maps
every displayed box back to a measurement, and verifies the winning slot,
top-five target rank, confidence vector, return state and output permissions.
Only the checker has access to reference identities.

## Several searches in one recording

Use a session to load the measured observations, fit-free models and
reusable graph for one recording, layout and method. Each call decodes the
selected frame and starts with a fresh probe. It never updates another
query's reference. The session keeps derived features in memory. Rebuild
it if its input cache or fitted parameters change.

```python
from pathlib import Path

from threadpoolctl import threadpool_limits

from mtmc.search import SearchSession, private_write

with threadpool_limits(limits=1):
    session = SearchSession("025", "seven", "listwise")
    box = [553, 186, 633, 622]
    result = session.search(camera=6, frame=2393, box=box)
    strict = session.search(camera=6, frame=2393, box=box, policy="strict")

private_write(Path(".local/balanced.json"), result)
private_write(Path(".local/strict.json"), strict)
```

The policy can be changed without rebuilding the index. The interface
retains the CLI's seed exclusion, unknown results, measured suggestions
and file permissions. Only the actual research adapter needs an indexed
recording. For a local timing and independence check, the following command
uses three recorded rough starts. It compares every output field from a
fresh search against the retained session and then repeats the first query.

```sh
python -m scripts.profile_search --method listwise --count 3
```

This measures elapsed time with a populated detection cache. It includes
verification and exact-frame crop extraction. It excludes the original
video indexing. It cannot establish live throughput or memory requirements
for a substantially longer recording.

## Optional second selection

Use the same 025 example to request a review from the seven-camera
listwise model. Only the review request is added to the original output.
No candidate is automatically approved.

```sh
mtmc search --recording 025 --layout seven --camera 6 --frame 2393 \
  --box 553 186 633 622 --method listwise --offer-review --out .local/offer.json
python -c 'import json; print(json.load(open(".local/offer.json")).get("review_request"))'
```

If candidates exist, each entry in `confirm_options` lists a report
second, camera and four pixel coordinates. Inspect the indicated frame
in the authorized recording. To decline, keep the first response. To
confirm a measured box, repeat the same search with `--confirm` followed
by its six integers in place of `--offer-review`. Choose a fresh output
file. There is no stateful update. The command recomputes the offer,
rejects an ambiguous or missing option and emits a separate `assisted`
result alongside the unmodified `listwise` result. The assisted response
excludes the supplied second as `reviewed` and never scores the seed.
The equivalent Python arguments are `offer_review=True` and
`confirm=selected_option`.

The request maximizes estimated probability that a different candidate
could match. The reviewer can only see five suggestions. The assisted
ranking combines two fresh searches with equal weights in log odds.
Decision forecasts reuse the single-selection model and may be
miscalibrated. This optional comparison is retrospective. See the
[review simulation](review-study.md) for its denominators and limitations.
Use `python -m scripts.check_feedback` for an offline wiring check with
a designated test option on 025. That option carries no claim of correctness.
