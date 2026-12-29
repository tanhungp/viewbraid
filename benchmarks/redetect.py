"""Optional RT-DETRv2 report detections. Keep the original 10 Hz observations between reports."""

import argparse
import json
import os
import subprocess
from itertools import batched
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image

from mtmc import dense
from mtmc.download import ROOT, R, check, manifest
from mtmc.runtime import WORK
from mtmc.vision import crop, verify

from .corpus import CAMERAS, RECORDINGS

SPEC = json.loads((ROOT / "manifests/rtdetr-v2-r18.json").read_text())
MODEL = R / "rtdetr-v2-r18"
VERSION = SPEC["revision"] + "-bilinear-rgb-640-v1"


def prepare(*, online: bool = False) -> None:
    MODEL.mkdir(exist_ok=True, parents=True, mode=0o700)
    for k, info in SPEC["files"].items():
        dest = MODEL / k
        if check(dest, info):
            continue
        if not online:
            raise FileNotFoundError("Missing RT-DETRv2 weights or metadata. Use --download.")
        url = f"https://huggingface.co/PekingU/rtdetr_v2_r18vd/resolve/{SPEC['revision']}/{k}"
        tmp = dest.with_suffix(f".{os.getpid()}.part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--max-time",
                "480",
                "--retry",
                "2",
                "--max-filesize",
                str(info["bytes"]),
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        if not check(tmp, info):
            raise ValueError("Detector digest mismatch")
        tmp.replace(dest)


def detections(conf: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COCO person scores and normalized cxcywh coordinates in the source frame."""
    half = center[:, 2:] * 0.5
    corner = np.column_stack((center[:, :2] - half, center[:, :2] + half))
    xy = np.rint(corner.clip(0, 1) * [1080, 720, 1080, 720]).astype(int)
    # Identical minimum stored score and pixel size as the released extractor.
    good = (conf >= 0.20) & (xy[:, 2] - xy[:, 0] >= 3) & (xy[:, 3] - xy[:, 1] >= 8)
    return conf[good], xy[good]


class Detector:
    def __init__(self, device: str):
        from transformers import RTDetrV2ForObjectDetection

        self.device = device
        self.model = (
            RTDetrV2ForObjectDetection.from_pretrained(
                MODEL, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(device)
        )
        if self.model.config.id2label[0] != "person":
            raise ValueError("Unexpected COCO label order")

    def predict(self, images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        pixels = np.stack(
            [np.asarray(im.resize((640, 640), Image.Resampling.BILINEAR)) for im in images]
        )
        with torch.inference_mode():
            data = (torch.from_numpy(pixels).float().permute(0, 3, 1, 2) / 255.0).to(self.device)
            out = self.model(pixel_values=data)
            return out.logits[:, :, 0].sigmoid().cpu().numpy(), out.pred_boxes.cpu().numpy()


def extract(detector: Detector, stem: str, dest: Path, batch: int) -> None:
    output = dest / f"{stem}.reports.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as f:
            if str(f["version"]) != VERSION:
                raise ValueError("Incompatible detector cache")
        return
    verify(stem + ".avi")
    start = monotonic()
    rows = []
    vectors = []
    count = 0
    for group in batched(dense.frames(R / (stem + ".avi"), 1), batch):
        scores, boxes = detector.predict([im for t, im in group])
        for (t, image), conf, center in zip(group, scores, boxes, strict=True):
            if t != count:
                raise ValueError("Unexpected report clock")
            count += 1
            for p, xy in zip(*detections(conf, center), strict=True):
                rows.append([t, p, *xy])
                vectors.append(crop(dense.pr, image, xy))
        if count % 100 == 0:
            print("Report detector", stem, count, round(monotonic() - start, 1), flush=True)
    tmp = output.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        allow_pickle=False,
        version=VERSION,
        n=count,
        actual=np.asarray(rows).reshape(-1, 6),
        dv=np.asarray(vectors, dtype="f").reshape(-1, 512),
    )
    tmp.replace(output)
    print("Complete", stem, count, len(rows), round(monotonic() - start, 1), flush=True)


def interleave(original: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Replace only ticks divisible by ten. Do not duplicate detections at a report."""
    other = original[original[:, 0] % 10 != 0]
    reports = np.column_stack((actual[:, 0] * 10, actual[:, 1:], np.arange(len(actual))))
    combined = np.concatenate((other, reports))
    return combined[np.argsort(combined[:, 0], kind="stable")]


def merge(stem: str, dest: Path) -> None:
    output = dest / f"{stem}.obs.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as result:
            if str(result["version"]) != VERSION:
                raise ValueError("Refusing to change an unrelated observation cache")
        return
    with (
        np.load(R / f"{stem}.obs.npz", allow_pickle=False) as orig,
        np.load(dest / f"{stem}.reports.npz", allow_pickle=False) as new,
    ):
        if orig["hz"] != 10 or orig["n"] != new["n"] or str(new["version"]) != VERSION:
            raise ValueError("Report and motion clocks do not agree")
        combined = interleave(orig["dense"], new["actual"])
        tmp = output.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(
            tmp,
            allow_pickle=False,
            version=VERSION,
            dense=combined,
            actual=new["actual"],
            dv=new["dv"],
            **{k: orig[k] for k in ("hz", "frames", "n", "labels", "lv")},
        )
        tmp.replace(output)


def attach_inputs(dest: Path, recordings: list[str]) -> None:
    optional = ["occlusion", "metadata", *(f"{s}.interruptions.npz" for s in recordings)]
    present = [key for key in optional if (R / key).exists()]
    for name in [*manifest(study=True), *(f"{s}.manual.npz" for s in recordings), *present]:
        # The compact replay audits participant overlap using all label tables.
        # Other recordings' videos and query caches remain unneeded.
        if name[:3].isdigit() and name[:3] not in recordings and not name.endswith(".json"):
            continue
        src = (R / name).resolve(strict=True)
        target = dest / name
        if not target.exists():
            target.symlink_to(src)
        elif not target.samefile(src):
            raise ValueError("Experiment cache already refers to another input")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "merge"))
    parser.add_argument("--out", type=Path, default=WORK / "rtdetr")
    parser.add_argument("--recordings", nargs="+", choices=RECORDINGS, required=True)
    parser.add_argument("--cameras", nargs="+", type=int, choices=CAMERAS, default=CAMERAS)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() == R.resolve():
        parser.error("The changed detector needs an independent cache")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    stems = [f"{s}_{c}" for s in args.recordings for c in args.cameras]
    if args.mode == "extract":
        import torch

        torch.set_num_threads(1)
        prepare(online=args.download)
        for k in ("pr.bin", "pr.xml", "pd.bin", "pd.xml"):
            verify(k)
        dense.worker()
        detector = Detector(args.device)
        for stem in stems:
            extract(detector, stem, args.out, args.batch)
    else:
        attach_inputs(args.out, args.recordings)
        for stem in stems:
            merge(stem, args.out)


if __name__ == "__main__":
    main()
