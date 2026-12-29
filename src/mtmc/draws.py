"""Stress test arbitrary video times and rough hand-drawn query rectangles."""

from collections import defaultdict

import numpy as np

from . import dense
from .ann import annotations
from .download import R
from .manual import decode_frame
from .scene import FOUR, Seed, iou
from .vision import crop, verify


def choose(s):
    # Same 4-camera source clicks evaluated against two search layouts.
    # At most one frame per third per person. The times are off the 1 Hz grid.
    frames: dict[int, dict[int, list[tuple[int, np.ndarray]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    report_lengths = []
    for cam in FOUR:
        gt = annotations(s, cam)
        report_lengths.append((max(gt) + 29) // 30)
        for frame, rows in gt.items():
            if (frame - 1) % 30 == 0:
                continue
            for pid, x, y, u, v in rows:
                box = np.array([max(0, x), max(0, y), min(1080, u), min(720, v)])
                if np.min(box[2:] - box[:2]) >= 3:
                    frames[pid][frame].append((cam, box))
    # Select only frames whose nearest reporting second is available.
    for pid in sorted(frames):
        rng = np.random.default_rng([92, int(s), int(pid)])
        valid = sorted(f for f in frames[pid] if (f - 1 + 15) // 30 < min(report_lengths))
        for block in np.array_split(valid, 3):
            if not len(block):
                continue
            f = int(rng.choice(block))
            opts = frames[pid][f]
            c, b = opts[int(rng.integers(len(opts)))]
            wh = b[2:] - b[:2]
            centre = 0.5 * (b[2:] + b[:2]) + wh * rng.uniform(-0.10, 0.10, 2)
            half = 0.5 * wh * rng.uniform(0.85, 1.15, 2)
            rough = np.rint(
                np.clip(
                    np.r_[centre - half, centre + half],
                    [0, 0, 0, 0],
                    [1080, 720, 1080, 720],
                )
            ).astype(int)
            assert (rough[2:] > rough[:2]).all()
            yield pid, c, f, b, rough


def get_clicks(s):
    dest = R / f"{s}.manual.npz"
    if not dest.exists():
        if not hasattr(dense, "pr"):
            dense.worker()
        for c in FOUR:
            verify(f"{s}_{c}.avi")
        arrays = defaultdict(list)
        for pid, c, f, b, z in choose(s):
            image = decode_frame(s, c, f)
            for k, v in [
                ("meta", [pid, c, f]),
                ("exact", b),
                ("rough", z),
                ("exact_v", crop(dense.pr, image, b)),
                ("rough_v", crop(dense.pr, image, z)),
            ]:
                arrays[k].append(v)
        np.savez(dest, allow_pickle=False, **{k: np.asarray(v) for k, v in arrays.items()})
    with np.load(dest) as dat:
        data = dict(dat)
    for i, (p, c, frame) in enumerate(data["meta"]):
        for kind in ["exact", "rough"]:
            v = data[kind + "_v"][i]
            a = Seed(int((frame - 1 + 15) // 30), int(c), data[kind][i], v[:256], v[256:])
            quality = iou(a.box[None], data["exact"][i][None])[0, 0]
            yield kind, int(p), int(frame), a, float(quality)
