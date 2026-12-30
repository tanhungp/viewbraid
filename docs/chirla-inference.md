# CHIRLA model setup and benchmark replay

Choose the result you need before downloading anything. The browser plays
video and displays saved measurements. The Python tools run the models
for authorized, prerecorded CHIRLA research.

| Goal | Start here | Output |
| --- | --- | --- |
| Watch 025 or 026 | [Playback quickstart](chirla.md) | Seven video tiles, no weights or search results |
| Verify the published study offline | [Checks below](#check-the-installation) | Integrity checks for 65 fitted parameter files and 254 aggregate panels |
| Reproduce the primary comparison | [Short CPU run on 006 and 007](replicate-study.md#shortest-primary-reproduction) | Aggregate CSV and JSON |
| Inspect the existing 025 example | [Indexed example and Studio review](#from-an-index-to-studio-review) | A private report with measured proposals and abstentions |

## Check the installation

Start at the root of a [source checkout](../README.md#run-the-generated-demo)
with Python 3.12 and uv. Skip the Node and demo steps for these checks.
They need no recordings or external model weights. The first install may
fetch Python packages.

```sh
umask 077
uv sync --frozen --python 3.12
uv run --frozen python -m benchmarks.freeze verify
uv run --frozen python -m benchmarks.archive verify
uv run --frozen mtmc inputs --help
uv run --frozen python -m mtmc.dense --help
uv run --frozen python -m benchmarks.primary --help
uv run --frozen mtmc search --help
```

## Prepare the CPU benchmark

1. Read the [authors’ conditions](https://huggingface.co/datasets/bdager/CHIRLA),
   [data notes](../data/README.md) and [model notices](../THIRD_PARTY.md).
   Obtain access independently. Follow [the environment setup](replicate-study.md#first-check-the-frozen-study)
   in one POSIX shell. Put curl, FFmpeg and ffprobe on PATH. The study
   used version 7.1.6 of both FFmpeg tools. Studio’s playback wrapper alone
   does not provide that toolchain.
2. Follow [the compact recipe](replicate-study.md#shortest-primary-reproduction).
   The input step verifies sizes and SHA-256. Add `--download` only for
   authorized acquisition. Use `mtmc inputs --which study --videos 006 007`
   to recheck locally. The selection limits video files only. Its 1.44 GB
   includes 14 AVIs, all 70 label files, the source list and four Intel files.
   The benchmark expects flat names such as `006_1.avi` and `006_1.json`
   in `MTMC_CACHE`. Studio also accepts the authors’ video folders directly.
3. The default install includes OpenVINO. The input step supplies Intel
   retail detector 0013 (`pd.xml` and `pd.bin`) and embedding model 0286
   (`pr.xml` and `pr.bin`). Dense extraction runs on CPU and writes private
   10 Hz `*.obs.npz` indexes. The comparison uses the checked-in fitted
   parameters without training. Use a fresh cache after changing models or
   decoders.
4. Look for `.local/compact/primary_seven.csv` and `primary_seven.json`.
   Compare `methods.listwise.paired` with the [published results](results.md).
   The primary ranker trailed the gallery, 56.222% versus 58.887% top-1.
   Decoder differences can change results. Compare methods on the same index.

The [optional RT-DETRv2 comparison](replicate-study.md#short-alternate-detector-replay)
adds a 1 Hz overlay to the Intel index. Keep both caches. For this overlay
or the [DINOv2 comparison](appearance.md), use a separate PyTorch environment
with `device=cpu` or, on supported Apple hardware, `device=mps`. The [full study](replicate-study.md#full-inputs-and-comparison-encoders)
uses over 9 GB of inputs plus features and environments. Budget several
hours on a laptop. That estimate covers the full study. No portable runtime
estimate is available for the compact run.

## From an index to Studio review

The compact study does not index 025. For the published seven-view
[025 example](search.md), select `025` in both the study input and dense
indexing steps instead of `006 007`. The legacy `--example` shortcut indexes
only four views. The [example script](../examples/retrieve.sh) uses a fixed
benchmark reference and writes a private JSON file at a new output path.
The default `listwise` method produces a different report from the
`association` method required by the full 025 review viewer.

To inspect a previously prepared seven-camera `association` report, follow
[Review an existing 025 result](studio.md#review-an-existing-025-result)
with the original AVIs and a fresh output directory. A study summary CSV
or a playback-only folder cannot supply those reports. The 026 viewer
supports video only. Ranking scores are uncalibrated. Review unknowns
and abstentions separately. Keep recordings, features, queries, decisions
and individual results local and out of Git.
