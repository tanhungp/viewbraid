# ViewBraid code and separate materials

Copyright 2026 Pham Tan Hung. The [Apache License, Version 2.0](LICENSE)
covers the author's original software, including the Python package,
benchmark programs, Studio source, scripts, examples and tests. The
[NOTICE](NOTICE) file provides attribution. These notes describe scope
and provenance. They do not change the Apache licence.

## What the code licence covers

The grant applies to original source and its compiled forms. The generator
code is covered. No new rights are granted here in recordings, generated
media, annotations, results, documentation, publications or artwork.
The ViewBraid name, logos and marks in `assets/brand/` are outside the
code grant. See section 6 of LICENSE for customary attribution and trademark
limits. Check separate rights before sharing a branded or media-bearing build.

The fitted parameters and calibration tables in `src/mtmc/models/` and
`benchmarks/frozen/` are research artifacts. Input inventories under
`src/mtmc/manifests/` and evidence in `benchmarks/published/` and
`benchmarks/results/` are separate from the programs that read them.
The code licence does not assign a licence to these materials, even when
included in a Python package. Preserve source credits and check the terms
applicable to each artifact. Where rights are unclear, obtain permission
before redistribution.

## Research inputs

- **CHIRLA** by Bessie Domínguez-Dager, Felix Escalona, Francisco
  Gómez-Donoso and Miguel Cazorla, University of Alicante. See the
  [dataset release](https://doi.org/10.57760/sciencedb.20543),
  [paper](https://doi.org/10.1038/s41597-025-06425-3) and
  [authors’ access and usage conditions](https://huggingface.co/datasets/bdager/CHIRLA).
  The release lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Adaptations include frame selection, silent transcoding, schematic room
  layout, sampling, association fits and aggregate evaluation. Respect
  consent, privacy and access conditions. Keep research inputs, individual
  outputs, private viewers and derived features in authorized storage.
- **NVIDIA Physical AI Smart Spaces 2024**. The optional diagnostics
  sample annotations and compute joint visibility and evaluation summaries.
  See the [public dataset and citation list](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces),
  [Wang et al.](https://arxiv.org/abs/2610.02580) and
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Separate challenge terms may apply to other releases.

No dataset or external network weights are bundled. Neither the project
licence nor a file checksum establishes permission to use a dataset or
model for a different purpose.

## Models and tools

- Intel Open Model Zoo [retail detector 0013](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-detection-retail-0013/model.yml)
  and [retail embedding model 0286](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0286/model.yml)
  are obtained separately. See the model manifests and
  [upstream clarification](https://github.com/openvinotoolkit/open_model_zoo/issues/4059).
- Optional [Meta DINOv2](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
  and [Peking University RT-DETRv2](https://huggingface.co/PekingU/rtdetr_v2_r18vd/tree/5650961749fa93567c0d46fc7f43ea4f9e914107)
  use pinned revisions. Consult each publisher's model card and licence.
  Training-data rights have not been independently verified.
- Python and JavaScript packages, native libraries, browser binaries,
  fonts and codecs retain their own terms. Review installed distributions
  and [the FFmpeg build](https://ffmpeg.org/legal.html) separately. The
  Studio developer kit includes build metadata and no installed packages.

The source repository includes [historical component notices](https://github.com/tanhungp/viewbraid/blob/main/docs/handover/notices.md),
[visual model provenance](https://github.com/tanhungp/viewbraid/blob/main/docs/appearance.md)
and [Studio dependency notices](https://github.com/tanhungp/viewbraid/blob/main/studio/RELEASE.md).
Historical import notes and the original study plan describe earlier
snapshots. They do not specify the current code licence.
