# Optional visual features

This comparison holds the detector boxes, report times, seed boxes and labels fixed.
The baseline embeds the exact selected frame and candidate crops with Intel
person-reidentification-retail-0286. A second experiment adds a frozen generic
[DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small) from Meta.
[Oquab et al.](https://arxiv.org/abs/2304.07193) trained general visual
features without person identity supervision. This comparison makes no claim
that the pretraining corpus is independently audited.

The [model revision](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
is marked Apache-2.0. The [manifest](../src/mtmc/manifests/dinov2-small.json)
pins the config and 88,249,960-byte safetensors by SHA-256. The loader uses
an installed architecture, disables hub loading and takes only local verified
safetensors. No weights, crops or visual feature arrays ship in Git.

The encoder resizes an RGB detection to 140 × 280 with bicubic interpolation
and applies ImageNet normalization. A 10 × 20 patch grid preserves the entire
rectangle. The output contains a unit class token and four normalized averages
of unit patch tokens from equal horizontal bands. These are deliberately
simple visual measurements. Training decides how much each one matters.

## Running

After verifying and extracting the desired inputs as in the
[reproduction guide](reproduction.md), keep the same environment variables
and run from the project root. This optional environment keeps torch out of
the default install. Use the CPU build appropriate for your platform or set
`device=mps` on supported Apple hardware. The experiments on this Mac used
float32 MPS and batch size 16. Expect small numerical differences across backends.

```sh
uv venv --python 3.12 .local/vision-env
v="$PWD/.local/vision-env/bin/python"
uv pip install --python "$v" -e . -r benchmarks/vision-requirements.txt
export HF_HUB_OFFLINE=1
device=mps
"$v" -m mtmc.dino --download --device "$device"
"$v" -m benchmarks.draw_features --device "$device" \
  --recordings 000 004 020 024 025 026 001 002 006 007
```

The explicit download uses an HTTPS transfer of the two pinned files.
Subsequent runs can omit `--download`. Detector crops are encoded at 1 Hz,
including weak boxes retained by the index. Scoring selects the same subset
as the baseline and checks time, camera, score and coordinates. The second
command uses ground truth only for research query simulation. User-supplied
rectangles are decoded and encoded directly from the selected frame.

## Detector comparison

[RT-DETRv2](https://arxiv.org/abs/2407.17140) is a transformer detector.
The [Peking University R18 checkpoint](https://huggingface.co/PekingU/rtdetr_v2_r18vd/tree/5650961749fa93567c0d46fc7f43ea4f9e914107)
is marked Apache-2.0 and trained on COCO. The
[manifest](../src/mtmc/manifests/rtdetr-v2-r18.json) pins the 80,904,640-byte
safetensors and the two source configs. Loader code comes from the pinned
Transformers package. No remote Python, public uploads or redistributed
detector weights are needed. The model card is not an audit of COCO rights.

The optional run resizes RGB frames directly to 640 × 640 with bilinear
interpolation, scales pixels by 1/255, takes the sigmoid of the person logit
and converts normalized center boxes to clipped source pixels. It retains
the existing minimum dimensions and score floors, with no extra NMS. It
uses these detections at 1 Hz and the unchanged Intel measurements at
every intervening 10 Hz tick. Local motion IDs are recomputed. A different
candidate set means any end-to-end difference also reflects the detector.
The proposal precision here is the fraction of measured detections matched
to a reference label. An unmatched proposal need not be background.

Use an empty, private directory for the second cache. Merge creates links
to the original verified research inputs and simulated query caches to avoid
duplicating the videos. The links depend on the original cache staying in place.
Run the following with the optional environment from the previous section.
The study inputs, full-rate indexing and simulated starts must be available.

```sh
alt="$PWD/.local/rtdetr"
sessions="000 004 020 024 025 026 001 002 006 007"
"$v" -m benchmarks.redetect extract --device "$device" --download \
    --out "$alt" --recordings $sessions
uv run --frozen python -m benchmarks.redetect merge --out "$alt" --recordings $sessions
uv run --frozen python -m benchmarks.detection --alternative "$alt" \
    --panels development historical stress primary same_day
```

Use a POSIX shell (for instance `sh`) for word splitting of `sessions` or pass
the recording names individually. Leave the original cache unchanged. Set
`MTMC_CACHE` to the second cache and change `MTMC_RUN` to an empty directory
before repeating the fit and scoring commands with the new observations.
