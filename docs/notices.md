# Attribution, dependencies and responsible use

## Data and adaptations

CHIRLA by Bessie Dominguez-Dager, Felix Escalona, Francisco Gomez-Donoso and Miguel Cazorla, University of Alicante. See the [Science Data Bank release](https://doi.org/10.57760/sciencedb.20543), [paper](https://doi.org/10.1038/s41597-025-06425-3), [author repository](https://github.com/bdager/CHIRLA) and [data card](https://huggingface.co/datasets/bdager/CHIRLA). Credit the authors and preserve the [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). Adaptations include camera and frame selection, masks, sampling, box forecasts, association, fitted research models, evaluation, overlays, chapter editing and encoding. No endorsement is implied.

Only short edited silent excerpts of recording 025 are in the new replay. The film carries attribution in the overlay and metadata. The masks use annotated upper-box areas and are approximate. Clothing, location and other cues remain visible. Treat the excerpts and any downloaded source material as personal data. Do not describe them as anonymous. Respect the data card's intended uses and exclusion of nonconsensual monitoring. This handoff is for authorized, consent-based analysis. Keep private data in controlled storage, restrict searches to approved users and purposes, log access and deletion, define retention, and provide a mechanism to challenge mistaken associations. Any new site needs an independent rights, privacy and safety review.

## Code and models

The active implementation uses a custom numerical tracker and graph scorer. It requires no NVIDIA service or third-party tracking framework. The numerical association and route parameters in models were fitted during this research. They do not contain a per-person appearance gallery. The Intel IR files are retrieved separately. Source code and model rights should be checked separately from rights to the data and resulting outputs.

| Component | Licence reference or verification point |
|---|---|
| NumPy, SciPy, scikit-learn | [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) and [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) use BSD-family terms. Inspect bundled native libraries in the chosen distributions. |
| Pillow | [HPND-style PIL terms](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| OpenVINO runtime | [Project licence](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE), Apache-2.0. Review the actual package notices. |
| Intel retail detector 0013 and person re-identification 0286 | [Detector manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-detection-retail-0013/model.yml), [embedding manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0286/model.yml), [weight clarification](https://github.com/openvinotoolkit/open_model_zoo/issues/4059). The Intel manifests refer to the project Apache-2.0 licence. The maintainers also confirmed Apache-2.0 for the 0286 pretrained weights in issue 4059. Verify the exact binaries and their allowed use. Full training-data lineage has not been independently established. |
| FFmpeg, ffprobe, curl, fonts and optional video encoder | Separate system tools. [FFmpeg licensing](https://ffmpeg.org/legal.html) varies by build. The replay builder uses libx264 and libass. No FFmpeg or codec binary is redistributed here. |
| Prior work | Frozen archives in history carry their original notes. Their alternative dependencies and commercial products mentioned in the survey are outside the active runtime. |

No blanket commercial clearance is asserted. Review original terms and third-party notices before redistribution or a new deployment. The documentation does not grant rights on behalf of the dataset authors, model publishers or the user's organization.

## Technical references

The main precedents are [Deep SORT](https://arxiv.org/abs/1703.07402) for motion and appearance, [ByteTrack](https://arxiv.org/abs/2110.06864) for using weak observations selectively, and [OC-SORT](https://arxiv.org/abs/2203.14360) for occlusion and extrapolation. The tracked state and association policy in this kit are custom. The reference papers are not measured baselines.
