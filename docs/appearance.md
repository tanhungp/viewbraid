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
