# Replicate the study

Start with [the model and inference guide](chirla-inference.md) to choose
a workflow and check the expected inputs and outputs.

**Only want to watch 025 or 026?** Follow the [seven-camera playback guide](chirla.md).
It skips annotation downloads, detector models, indexing and evaluation.

Use a private checkout and the [data terms](../data/README.md). The repository
contains fitted association parameters, reference manifests and aggregate
measurements. It contains no footage, reference labels, indexed observations,
query trajectories or downloaded neural networks. The commands below use a
POSIX shell, Python 3.12, uv, curl, FFmpeg and ffprobe 7.1.6. A minimal FFmpeg
build is described in [the original replay guide](reproduction.md). Hardware
and decoder differences can affect a box coordinate and then the association
history. Always compare the systems on the same locally indexed material.

## First check the frozen study

```sh
uv sync --frozen
umask 077
export PATH="$PWD/.venv/bin:$PWD/.local/ffmpeg/bin:$PATH"
export MTMC_CACHE="$PWD/.local/cache"
export MTMC_RUN="$PWD/.local/replication"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m benchmarks.freeze verify
python -m benchmarks.archive verify
pytest -q
pre-commit run --all-files
mtmc handoff --layout seven --exit 6 553 186 633 622
```

These checks use no footage. The tag `study-v1-lock` records the experiment
before opening either held-out panel. See [the original plan](study-plan.md)
and [the primary decision](decision.md). For the historical six-method study
and its original denominators see [reproduction.md](reproduction.md).

## With the existing study cache

After exporting the paths above, the two commands below use all the
original primary requests and check them against the full run. The
second uses the alternate measurements. Both compact replays agreed
with the full run on ranks, choices and aggregate counts for all nine
included methods. The second command needs both the RT overlay and
the original cache. A new checkout first needs the inputs described
in the following sections.

```sh
python -m benchmarks.primary --compare-run .local/study --out .local/recheck
MTMC_CACHE="$PWD/.local/rtdetr" MTMC_RUN="$PWD/.local/alt" \
  python -m benchmarks.primary --detector rtdetr --compare-run .local/study-rt \
  --out .local/recheck
```

## Shortest primary reproduction

Only two recordings supply video to this path. The command also verifies
the complete label inventory to measure overlap with training identities,
the source list and four original Open Model Zoo files. Pinned inputs total
1,438,414,413 bytes. A populated cache can be checked without `--download`.
The raw videos and all private outputs belong under ignored storage.

```sh
mtmc inputs --which study --videos 006 007 --download
python -m mtmc.dense --study --recordings 006 007 --workers 2
python -m benchmarks.primary --out .local/compact
```

This runs the main seven-camera contrast plus controls with no refitting,
optional encoder or detector overlay. It writes `primary_seven.csv` and
`primary_seven.json`. Read `methods.listwise.paired` for the primary
participant-resampling interval. For whole-query error runs see
`methods.listwise.policy`. For an equal volume read `matched` and
`matched_per_query`. For the denominator of each recovery rate see `events`.
The extra `--compare-run .local/study` checks each winner, rank,
competing-person flag and decision score against the full study before
calibration. The held-out same-day command uses `--panel same_day` after
indexing 001 and 002.

## Short alternate-detector replay

After completing the original compact replay, the following adds only the
RT-DETRv2 report overlay. Reuse the named vision environment in later steps.
Set `device=cpu` if the machine lacks MPS. This path requires the original
14 videos and associated 10 Hz indexes. It skips training and DINOv2.

```sh
uv venv --python 3.12 .local/vision-env
v="$PWD/.local/vision-env/bin/python"
uv pip install --python "$v" -e . -r benchmarks/vision-requirements.txt
export HF_HUB_OFFLINE=1
device=mps
"$v" -m benchmarks.redetect extract --device "$device" --download \
    --out .local/rtdetr --recordings 006 007
python -m benchmarks.redetect merge --out .local/rtdetr --recordings 006 007
MTMC_CACHE="$PWD/.local/rtdetr" MTMC_RUN="$PWD/.local/alt" \
  python -m benchmarks.primary --detector rtdetr --out .local/compact
```

The result uses the suffix `_rtdetr`. It includes the same gallery, listwise
and topology comparisons as the original compact replay, plus the stacked
association branch on both inputs. For exact parity with the full run append
`--compare-run .local/study-rt` to the alternate command. The per-camera
overlay links to the original files. Keep those files in place.

## Full inputs and comparison encoders

Continue in the same shell. Skip the environment creation and pip install if
you just ran the short overlay. The full 70-stream run requires over 9 GB of
public research inputs plus space for features and the two environments.
Allow several hours on a laptop. The CPU path supports the same pinned
architectures as Apple MPS. The recorded alternative encoder results used
MPS and float32. The [model notes](appearance.md) give checkpoint hashes,
data provenance and restrictions. The core environment has no torch dependency.

```sh
mtmc inputs --which study --download
python -m benchmarks.corpus --download-metadata
python -m benchmarks.occlusions --download
python -m benchmarks.coverage --decode
python -m mtmc.dense --study --workers 2
uv venv --python 3.12 .local/vision-env
v="$PWD/.local/vision-env/bin/python"
uv pip install --python "$v" -e . -r benchmarks/vision-requirements.txt
export HF_HUB_OFFLINE=1
device=mps
"$v" -m mtmc.dino --device "$device" --download
"$v" -m benchmarks.draw_features --device "$device" \
  --recordings 000 004 020 024 025 026 006 007 001 002
python -m benchmarks.interruptions --features-only --panels primary same_day
"$v" -m benchmarks.redetect extract --device "$device" --download \
  --out .local/rtdetr --recordings 000 004 020 024 025 026 006 007 001 002
python -m benchmarks.redetect merge --out .local/rtdetr \
  --recordings 000 004 020 024 025 026 006 007 001 002
```

The merge links verified inputs and the same off-grid selections into the
alternative cache. It replaces measured reports and keeps nine intermediate
motion samples each second. Keep the original cache in place. The data
adapters verify raw checksums. Use fresh working directories after changing
a decoder, a network, parameters or local tracker. A report cache from
another build can be internally consistent and still describe different
measurements. The frame audit caches counts by video digest and FFprobe
version. Clear that private audit directory when switching between builds
of the same version.

## Restore the fits or train new ones

```sh
python -m benchmarks.freeze restore
```

Restore checks the hashes and model-to-calibration relationships in
`benchmarks/frozen/manifest.json`. Existing, distinct models cause a
conflict. A different local fit belongs in another run root. To **refit**
from scratch after full indexing, use the following separate directory.
Pass these same global path options to subsequent pipeline commands.
The script trains on 000 and 004 only. The calibration stage scores 020
and fits its policies, including the prefix, quality and fragment models.

```sh
for sensor in intel rtdetr
do
  for stage in fit calibrate
  do
    python -m benchmarks.pipeline "$stage" --detector "$sensor" \
      --root .local/refit --cache .local/cache --alternate .local/rtdetr
  done
done
python -m benchmarks.freeze capture --root .local/refit --frozen .local/refitted-models
python -m scripts.check_refit --refit .local/refitted-models --out .local/refit-summary.json
```

The first Intel fit omitted an explicit `detector: intel` field in
`models-v1/fit.json`. The loader has the original Intel default. New fits
record the detector explicitly, which changes that metadata digest. Compare
numerical arrays and choices before attributing a hash difference to a model.
The comparison command first verifies both manifests. It accepts that
single default and the references to its verified digest, JSON formatting
and lossless changes in array storage. It exits with an error for any
other difference, including a changed cutoff or precision. The [refit receipt](../benchmarks/results/refit.json) records 55 identical files and ten equivalent metadata files, with every fitted value unchanged. Tiny optimizer
differences across hosts can affect exact coefficients.

## Score and report from restored models

Keep the default root `.local` for the following commands. Adding `--dry-run`
prints every module call without starting a fit or a search. Each stage can
run one panel at a time. `score` writes the private multi-method query files.
`variants` adds reliability, prefix-only replay and endpoint matching.
`report` can repeat without rescoring. Evaluation stages never update the
restored calibration, even for development.

```sh
python -m benchmarks.source_draws --panels primary same_day historical stress
for sensor in intel rtdetr
do
  for stage in score variants report diagnose continuity
  do
    python -m benchmarks.pipeline "$stage" --detector "$sensor" \
      --panels development historical stress primary same_day
  done
  python -m benchmarks.pipeline source_views --detector "$sensor" \
    --panels primary same_day historical stress
  python -m benchmarks.pipeline source_robustness --detector "$sensor" \
    --panels primary same_day historical stress
  python -m benchmarks.pipeline feedback --detector "$sensor" --panels historical stress
  python -m benchmarks.pipeline arrival_fit --detector "$sensor"
  python -m benchmarks.pipeline arrival --detector "$sensor" --panels historical stress
  python -m benchmarks.pipeline competition_fit --detector "$sensor"
  python -m benchmarks.pipeline competition --detector "$sensor" --panels historical stress
  python -m benchmarks.pipeline events --detector "$sensor" --panels primary same_day
  python -m benchmarks.pipeline outages --detector "$sensor" --panels historical primary same_day
done
python -m benchmarks.pipeline paired --panels development historical stress primary same_day
python -m benchmarks.primary --compare-run .local/study --out .local/compact
```

For example, `--layouts seven --variants prefix` restricts the secondary
comparison to the seven-view prefix method. The paired diagnostics need
both layouts and both matching study caches. Do not set the alternative
cache globally. The pipeline selects it in a subprocess and keeps the
original Intel cache separate.

The independent development-only experiment on ambiguous simultaneous
selections is available through the following commands. It was motivated
by a failure on historical data after the primary study was frozen.

```sh
python -m benchmarks.projection fit
python -m benchmarks.projection calibrate --out .local/reports/intel/projection
python -m benchmarks.projection report --panels historical stress \
  --out .local/reports/intel/projection
```

## Find the outputs

| Relative to `.local/reports` | Purpose |
| --- | --- |
| `intel/main` and `rtdetr/main` | Recording and pooled rankings, policies, coverage and recovery |
| `{sensor}/source_views` | Additional starts from every eligible camera and per-source breakdowns |
| `{sensor}/source_robustness` | Post hoc check on those same starts of four already frozen association scores |
| `{sensor}/prefix` | After-selection ticks shared by forward and retrospective methods |
| `{sensor}/quality` | Measurement validity versus identity accuracy |
| `{sensor}/transport` | Link representation, assignment and effect on retrieval |
| `{sensor}/continuity` | Seven-camera pooling weighted by possible within-track switches |
| `{sensor}/competition`, `{sensor}/competition_views` | Co-visible alternatives on original and expanded starts, previously seen sessions only |
| `{sensor}/arrival` | Exploratory first-return distribution over all future measured boxes and controls |
| `{sensor}/feedback` | One optional confirmation on seen recordings and automatic or adverse controls |
| `{sensor}/drift` | Same-rival and any-error intervals, participant influence |
| `{sensor}/selectivity` | Precision and wrong-person exposure over retrospective coverage budgets |
| `{sensor}/diagnostics` | Common-clock camera restriction and IoU sensitivity |
| `{sensor}/outages` | Exact versus rough initial selections and removal of measurements for 5 or 20 seconds |
| `{sensor}/events` | Author-defined interruption endpoints |
| `handoff` | Conditional next-view diagnostic from true departures |
| `failures` | Same physical intervals across detectors and methods, with box alignment diagnostics |
| `paired` and `detectors.json` | Changed measurements and fixed absolute budgets |

See [the search guide](search.md) for the actual one-box command and the
independent end-to-end checker. The primary reproduction cannot run the
025 example until 025 is indexed, since it downloads only 006 and 007.

## Audit the published aggregate tables offline

```sh
python -m benchmarks.archive verify
python -m benchmarks.archive extract --reports .local/reference
```

The [result directory](../benchmarks/results/study/) contains seven CSV
tables and a compressed JSON archive. Verification checks hashes, expected
panel names, counts against component recordings, shared error windows,
claim accounting, common candidate availability and the ordering of top-k
results. Extracting into another directory leaves private outputs in place.
The archive contains no individual search histories. The reference reports
and local outputs may differ slightly after re-indexing.

To collect a complete new run, include the [continuity](continuity.md) and
[simultaneous-view](simultaneous.md) diagnostics. The additional continuity
models fit and calibrate during the seven-camera calibration stage and ship
with the frozen parameters. For a local aggregate comparison run the following.

```sh
python -m benchmarks.archive pack --reports .local/reports --archive .local/aggregates
python -m benchmarks.archive verify --archive .local/aggregates
```

In the rankings table, rows marked `prefix` compare methods only on ticks
after selection. Other groups use both directions. The source_views group uses its own
starting distribution and must be interpreted separately. Compare the
post hoc source_robustness rows to those from source_views. The archive
checks that both share identical gallery and listwise scores. Each chosen method
receives four rows in the claims table. `policy` and `strict_policy` are
fixed operating points. `matched` and `matched_per_query` select a number
of returns retrospectively over the panel or per seed. Selectivity curves
also use retrospective counts, so they cannot define a deployable cutoff.
The extra association and route ablations on the outage windows are post hoc.
The [next-observation study](next-observation.md) has its own explicit
`arrival_fit` stage. It leaves the frozen parameters untouched. Its development
report stores all fitted coefficients, operating points and digests. The
`arrivals.csv` file groups endpoints by recording. Sum the numerator and
denominator across recordings first. The terminal counts apply to the entire
recording and repeat on each subset row.
The recovery table distinguishes `gap`, `mistake` on common gallery errors
and `own_mistake` from each method's own returned boxes. The separate
[feedback](review-study.md) table uses the unassisted listwise search as
its reference. All rows omit the review tick and some omit the five
seconds around it. Do not pool those populations.

The [competing-source study](competition.md) fits its own choice odds
on the two training recordings and calibrates on 020. The report stage
reads the study and expanded-start caches and uses only the previously
seen panels. The JSON diagnostics retain solver convergence, matched
source counts and all outcomes on common worst intervals. In the CSVs,
look up its comparison rows under `main` for original starts and
`source_views` or `source_robustness` for expanded starts. The archive
checks all of these controls before dropping redundant CSV rows.

## Rebuild the private report

From the repository root, choose a new output file. The report describes
the committed study, including its fixed editorial conclusions. Do not
use that text to characterize a different set of measurements.

```sh
uv run --frozen --group report python -m scripts.report --out .local/study.pdf
```

The PDF reads the verified archive and the indexed-query timing receipt.
It contains aggregate results and references. No study input is required.

## Checks completed for this handoff

On the indexed cache, each of the eight learned methods was run through
the actual CLI on one off-grid 025 start for each detector and layout.
The seven-view checks used balanced decisions and the four-view checks
used strict decisions. The four [receipts](../benchmarks/results/replay/)
named `cli-*.json` cover 32 searches and 7,936 scored report times. The
largest absolute difference in the first-choice probability vector was
zero. Repeating the run after adding optional feedback produced identical
JSON documents. The original and separately assisted branches were also
checked at all 267 non-seed and non-review times for both detectors.

An offline wheel was installed in an empty Python environment. Its
association, listwise and prefix-listwise outputs on seven cameras
were byte-identical to the source checkout on both detector sets.
Both paired commands in [the query guide](search.md) ran on the RT cache.
The gallery choices and return states agreed with the full run at all
268 non-seed ticks. To check a separate installation, pass its absolute
executable path with `--cli` to `python -m scripts.check_learned`.
No per-request outputs belong in the repository.
