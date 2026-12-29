"""Construct camera-stratified off-grid starts. Keep reference labels in the evaluator."""

import argparse
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from mtmc import dense
from mtmc.ann import annotations
from mtmc.benchmark import Trial
from mtmc.manual import decode_frame
from mtmc.scene import SEVEN, Seed
from mtmc.vision import crop, verify

from .study import PANELS, store_private


def rough(label: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = label[2:] - label[:2]
    center = (label[:2] + label[2:]) * 0.5 + size * rng.uniform(-0.1, 0.1, 2)
    half = 0.5 * size * rng.uniform(0.85, 1.15, 2)
    return np.rint(np.clip(np.r_[center - half, center + half], 0, [1080, 720, 1080, 720])).astype(
        int
    )


def for_camera(recording: str, camera: int, rows: dict, length: int) -> Iterator[list[int]]:
    valid: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for frame, items in sorted(rows.items()):
        if (frame - 1) % 30 == 0 or (frame + 14) // 30 >= length:
            continue
        for pid, x, y, r, b in items:
            box = np.array([max(0, x), max(0, y), min(1080, r), min(720, b)])
            if np.min(box[2:] - box[:2]) >= 3:
                valid[int(pid)].append((frame, box))
    for pid, seq in sorted(valid.items()):
        rng = np.random.default_rng([93, int(recording), pid, camera])
        for part in np.array_split(np.arange(len(seq)), 3):
            if len(part):
                f, label = seq[int(rng.choice(part))]
                xy = rough(label, rng)
                yield [pid, camera, f, *xy.tolist()]


def choices(recording: str) -> np.ndarray:
    for cam in SEVEN:
        verify(f"{recording}_{cam}.json")
    rows = {c: annotations(recording, c) for c in SEVEN}
    length = min((len(v) + 29) // 30 for v in rows.values())
    selected = [a for c in SEVEN for a in for_camera(recording, c, rows[c], length)]
    return np.asarray(selected, dtype=int).reshape(-1, 7)


def make(recording: str, out: Path) -> None:
    path = out / f"{recording}.npz"
    samples = choices(recording)
    for camera in np.unique(samples[:, 1]):
        verify(f"{recording}_{camera}.avi")
    if not path.exists():
        if not hasattr(dense, "pr"):
            for name in ("pd.bin", "pd.xml", "pr.bin", "pr.xml"):
                verify(name)
            dense.worker()
        vectors = np.stack(
            [
                crop(dense.pr, decode_frame(recording, int(cam), int(frame)), xy)
                for _, cam, frame, *xy in samples
            ]
        )
        store_private(path, dict(rows=samples, vectors=vectors))
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], samples)
        if f["vectors"].shape != (len(samples), 512) or not np.isfinite(f["vectors"]).all():
            raise ValueError("Misaligned camera-stratified features")
    print(recording, len(samples), dict(Counter(samples[:, 1].tolist())), flush=True)


def trials(recording: str, out: Path) -> Iterator[Trial]:
    with np.load(out / f"{recording}.npz", allow_pickle=False) as f:
        samples, vectors = f["rows"], f["vectors"]
    np.testing.assert_array_equal(samples, choices(recording))
    for (pid, cam, frame, *xy), vec in zip(samples, vectors, strict=True):
        seed = Seed(int((frame + 14) // 30), int(cam), np.asarray(xy), vec[:256], vec[256:])
        yield Trial("draw", int(pid), seed, int(frame))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(".local/source-draws"))
    p.add_argument("--panels", nargs="+", choices=tuple(PANELS), required=True)
    args = p.parse_args()
    os.umask(0o077)
    for panel in args.panels:
        for recording in PANELS[panel]:
            make(recording, args.out)


if __name__ == "__main__":
    main()
