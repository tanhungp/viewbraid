"""Optional appearance index on fixed detector crops. No annotations enter this module."""

import argparse
import json
import os
import subprocess
from collections.abc import Iterable, Iterator
from itertools import batched
from pathlib import Path

import numpy as np
from PIL import Image

from .dense import frames
from .download import ROOT, R, check
from .manual import decode_frame
from .scene import Obs, norm
from .vision import verify

SPEC = json.loads((ROOT / "manifests" / "dinov2-small.json").read_text())
VERSION = SPEC["revision"] + "-rgb-140x280-cls-4bands-v1"
SHAPE = (5, 384)
MODEL = R / "dinov2-small"


def prepare(folder: Path = MODEL, *, download: bool = False) -> None:
    """Fetch only the fixed JSON config and safetensors. No hub code or pickle."""
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    for name, info in SPEC["files"].items():
        dest = folder / name
        if check(dest, info):
            continue
        if not download:
            raise FileNotFoundError(f"Missing or unverified {name}. Run mtmc.dino --download.")
        url = f"https://huggingface.co/facebook/dinov2-small/resolve/{SPEC['revision']}/{name}"
        tmp = folder / f"{name}.{os.getpid()}.part"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "2",
                "--max-time",
                "600",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
        if not check(tmp, info):
            raise ValueError(f"Unexpected DINOv2 bytes for {name}")
        tmp.replace(dest)


def resize(image: Image.Image, box: np.ndarray) -> np.ndarray:
    """Preserve the full measured crop. Right and bottom coordinates are exclusive."""
    left, top, right, bottom = map(int, box)
    crop = image.crop((left, top, right, bottom)).resize((140, 280), Image.Resampling.BICUBIC)
    return np.asarray(crop, dtype=np.uint8)


def pool_tokens(output: np.ndarray) -> np.ndarray:
    """Keep the class token and four equal bands of unit-normalized patch tokens."""
    cls = output[:, :1]
    patches = norm(output[:, 1:]).reshape(len(output), 4, 50, SHAPE[1])
    return norm(np.concatenate((cls, patches.mean(axis=2)), axis=1)).astype(np.float32)


class Encoder:
    def __init__(self, device: str, folder: Path = MODEL) -> None:
        import torch
        from transformers import Dinov2Model

        prepare(folder)
        self.device = device
        self.model = (
            Dinov2Model.from_pretrained(folder, local_files_only=True, use_safetensors=True)
            .eval()
            .to(device)
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    def encode(self, crops: Iterable[np.ndarray], batch: int = 16) -> np.ndarray:
        import torch

        chunks = []
        with torch.inference_mode():
            for images in batched(crops, batch):
                x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
                x = ((x - self.mean) / self.std).to(self.device)
                output = self.model(x).last_hidden_state.cpu().numpy()
                chunks.append(pool_tokens(output))
        if not chunks:
            return np.empty((0, *SHAPE), dtype=np.float32)
        return np.concatenate(chunks)

    def selected(self, recording: str, camera: int, frame: int, box: np.ndarray) -> np.ndarray:
        verify(f"{recording}_{camera}.avi")
        return self.encode([resize(decode_frame(recording, camera, frame), box)])[0]


def save_index(out: Path, rows: np.ndarray, vectors: np.ndarray) -> None:
    if vectors.shape != (len(rows), *SHAPE) or not np.isfinite(vectors).all():
        raise ValueError("Invalid DINOv2 index")
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, allow_pickle=False, version=VERSION, rows=rows, vectors=vectors)
    tmp.replace(out)


def read_index(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if str(data["version"]) != VERSION:
            raise ValueError(f"Descriptor configuration changed for {path.name}")
        rows, vectors = data["rows"], data["vectors"]
    if vectors.shape != (len(rows), *SHAPE) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid descriptor data in {path.name}")
    return rows, vectors


def index_camera(stem: str, encoder: Encoder, batch: int, root: Path = R) -> None:
    """Extract once per camera in detector order, retaining all report detections."""
    out = root / f"{stem}.dino.npz"
    with np.load(root / f"{stem}.obs.npz", allow_pickle=False) as stream:
        rows = stream["actual"]
        length = int(stream["n"])
    if out.exists():
        np.testing.assert_array_equal(rows, read_index(out)[0])
        return
    verify(stem + ".avi")

    def crops() -> Iterator[np.ndarray]:
        count = 0
        for second, image in frames(root / (stem + ".avi"), 1):
            for row in rows[rows[:, 0] == second]:
                yield resize(image, row[2:])
            count += 1
        if count != length:
            raise ValueError("Camera descriptor clock differs from detector clock")

    save_index(out, rows, encoder.encode(crops(), batch))
    print("DINOv2", stem, len(rows), flush=True)


def aligned(recording: str, obs: Obs, cameras: tuple[int, ...], root: Path = R) -> np.ndarray:
    """Check box, time, score and slot order. No labels or participant lookup."""
    out = np.zeros((*obs.shape, *SHAPE), dtype=np.float32)
    for camera in cameras:
        rows, vec = read_index(root / f"{recording}_{camera}.dino.npz")
        keep = (rows[:, 0] < len(obs.cam)) & (rows[:, 1] >= 0.35)
        t, j = np.where(obs.cam == camera)
        expected = np.column_stack((t, obs.conf[t, j], obs.box[t, j]))
        np.testing.assert_array_equal(rows[keep].astype("f"), expected.astype("f"))
        out[t, j] = vec[keep]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true", help="Fetch the verified model if absent")
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--recordings", nargs="+", help="Optional recording IDs, e.g. 000 004")
    args = ap.parse_args()
    prepare(download=args.download)
    sources = sorted(R.glob("???_?.obs.npz"))
    stems = [
        p.name.split(".")[0]
        for p in sources
        if not args.recordings or p.name[:3] in args.recordings
    ]
    if not stems:
        ap.error("Index the detector observations first")
    encoder = Encoder(args.device)
    for stem in stems:
        index_camera(stem, encoder, args.batch)


if __name__ == "__main__":
    main()
