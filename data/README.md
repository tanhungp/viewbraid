# Research inputs

## Synthetic handoff diagnostics

The [benchmark loop](../docs/benchmark-loop.md) uses NVIDIA's
[Physical AI Smart Spaces 2024](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces)
synthetic labels and calibration under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [input definitions](../benchmarks/smartspaces.py) pin the public
release revision, byte lengths and SHA-256 hashes. See the loop guide for
attribution, adaptations, split and limitations. Keep downloads in the
ignored cache and individual histories out of Git.

## CHIRLA

For local viewing, follow the [CHIRLA playback quickstart](../docs/chirla.md).
Only seven verified videos per selected recording are required. The broader
manifests below are for research replication.

CHIRLA by Bessie Dominguez-Dager, Felix Escalona, Francisco Gomez-Donoso and
Miguel Cazorla, University of Alicante. The [release](https://doi.org/10.57760/sciencedb.20543)
uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [paper](https://doi.org/10.1038/s41597-025-06425-3),
[author repository](https://github.com/bdager/CHIRLA) and
[dataset card](https://huggingface.co/datasets/bdager/CHIRLA).
Adaptations include temporal sampling, crop perturbation, detection, linking,
association modelling and evaluation. No endorsement is implied.

This study uses only the intended consented research benchmark. The sample
includes 22 individuals in one setting and cannot establish generalization
or demographic fairness. The card excludes nonconsensual monitoring.
Anonymous benchmark numbers do not make images or features anonymous.

[Input manifests](../src/mtmc/manifests/) ship with the Python package.
The baseline pins 76 artifacts, including the inventory, public research data
and Intel Open Model Zoo inputs. See [component notices](../docs/handover/notices.md)
for code, models and data. Nothing downloads during installation or unit tests
except the declared packages. Keep the cache private and outside Git.

## Audit the recording clock

Run the command below after the input inventory is present. Append
`--inventory-only` to check mapping without reading label contents or videos.

```sh
uv run --frozen python -m benchmarks.corpus --download-metadata
```

The [author metadata](https://github.com/bdager/CHIRLA/tree/ae4534fed8ac28cd7068d66f10e53aa4c672e8e5/benchmark/metadata)
contains four tracking CSVs. Each row identifies a target, a camera with
a timestamp, a sequence and an image path with a frame number. These files
are verified separately from the study inputs. The audit checks paths in
the V2 inventory, the paired video and JSON stem, exact one-based frame
keys, nominal video rates, PTS origin, dimensions and label presence at the
named frame and its neighbors. It stores counts only. The official tracking
training rows are from 004 and 026. This custom query benchmark uses a
different, documented recording partition. No official tracking score is claimed.

The frame clocks start at zero in the benchmark. Only one source filename,
camera 1 of 000, is one second earlier than the other six in that session.
A wall-clock stamp rounded to seconds cannot establish an exact correction.

## Verified coverage of the private study cache

The complete incremental manifest adds 69 inputs to the 76 baseline files.
Together they total 9,088,450,315 bytes. First-use SHA-256 digests for the
additional assets pin the files retrieved from the same author inventory.
They are local reproducibility checks, not signatures by the authors.
The four separate tracking CSVs add 171,288 bytes.

The [aggregate audit](../benchmarks/results/corpus.json) found 596,345 source
frames in 70 videos and 963,554 label boxes. All 1,296 CSV references had
a matching ID at the specified frame. The labels contained 21 distinct
numeric IDs across the ten synchronized recordings. This count measures
the inspected V2 files. It differs from the paper's 22 participants.
Only one of seven labelled participants on the primary test date was absent
from both model fitting and calibration. An unseen participant may have no
eligible query, so the score tables independently count evaluated participants.

## Author interruption metadata

Run the following after the full-cache verification. The download flag fetches
87 small JSON files from the same pinned inventory (355,726 bytes combined)
and the CSVs if missing. Omit it for offline validation.

```sh
uv run --frozen python -m benchmarks.occlusions --download
```

The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12852133/) describes a
one-to-five-second brief category. The [audited V2 files](../benchmarks/results/occlusions.json)
have 941 events with **5 to 148 missing frames** at 30 Hz. Of those, 483
last under one second. The multiple-person category is a nested subset of
116 events, including 86 shorter than a second. Use the actual endpoints.
All supplied endpoint boxes, IDs, frames and camera names agree with the
source files. No target labels occur inside those gaps on the named camera.

The 1,128 brief CSV rows identify only 1,128 of 1,881 distinct JSON endpoints.
The corresponding counts for multiple people are 168 of 232. Pairing
consecutive CSV rows would be unsafe. During 663 brief events an additional
camera has at least one target label. During 609 a different view is
available on every missing frame. The available view can change. This
check uses the same nominal frame clock as the primary study.

## Decoded streams and usable views

Rebuild [the coverage table](../benchmarks/results/coverage.json) with
`python -m benchmarks.coverage --decode --out benchmarks/results/coverage.json`.
For each input FFprobe 7.1.6 counted the same number of decoded frames as
the AVI header and one-based label table. The total was 596,345. The
decoder reported bitstream errors in 006 camera 4 and 007 camera 4, with
6,301 and 7,566 frames respectively. Both files matched the pinned
checksums. Both have empty label tables at every frame. Error concealment
can still change detections or create distracting proposals. All views
remain present in the evaluation.

| Recording | Common seconds | Cameras with labels at 1 Hz | Unique participant-seconds | Seen in multiple views |
| --- | ---: | --- | ---: | ---: |
| 000 | 296 | 1–7 | 1,931 | 571 |
| 004 | 285 | 1–7 | 1,807 | 703 |
| 020 | 464 | 1–7 | 5,234 | 1,306 |
| 024 | 566 | 1–7 | 3,795 | 2,422 |
| 025 | 269 | 1–7 | 1,610 | 511 |
| 026 | 258 | 1–7 | 2,308 | 880 |
| 001 | 130 | 1–5 | 1,161 | 516 |
| 002 | 112 | 1–4 | 982 | 446 |
| 006 | 208 | 1, 2, 3, 5 | 1,309 | 523 |
| 007 | 250 | 1, 2, 3 | 1,467 | 751 |

Columns count all participants once at each nominal report, before any
query or seed selection. An empty label set cannot establish that nobody
was present. Of the four restricted cameras (3, 4, 6, 7), only camera 3
contains labels in 006 and 007. This makes these restricted results
informative about lost coverage and single-view retrieval. They provide
no direct evidence about routing between the four cameras.
