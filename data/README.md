# Research inputs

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
