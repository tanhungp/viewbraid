"""Generate a finite local archive and optional review results from the encoded media."""

import argparse
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening

from mtmc.scene import norm
from mtmc.scoring import top
from mtmc.search import private_write

from .scene import FPS, H, W, background
from .sources import EPOCH, Generated, Loopback, Source, Window, decoded, iso

WINDOWS = (
    Window(1, 0, 24),
    Window(2, 0, 11),
    Window(2, 11, 24),
    Window(3, 0, 14),
    Window(3, 17, 24),
    Window(4, 2, 24),
)
CUTOFF = 0.98  # descriptive colour-similarity rule, never an identity probability


@dataclass
class Measurement:
    camera: int
    second: int
    xyxy: list[int]
    colour: np.ndarray


def measure(frame: Image.Image, camera: int, second: int) -> Measurement | None:
    """One high-chroma robot per synthetic lane. No schedule, labels or reference IDs."""
    rgb = np.asarray(frame)
    mask = binary_opening(np.ptp(rgb, axis=2) > 142, structure=np.ones((3, 3)))
    y, x = np.nonzero(mask)
    if len(x) < 600:
        return None
    box = [
        max(0, int(x.min()) - 5),
        max(0, int(y.min()) - 5),
        min(W, int(x.max()) + 6),
        min(H, int(y.max()) + 19),
    ]
    return Measurement(camera, second, box, norm(rgb[mask].mean(axis=0)))


def query(rows: list[Measurement], seed: Measurement, cameras: list[int], seconds: int) -> dict:
    """Use the unmodified stable top-K primitive, with an explicit demo-only score."""
    slots = {(m.second, cameras.index(m.camera)): m for m in rows}
    scores = np.zeros((seconds, len(cameras)))
    active = np.zeros_like(scores, dtype=bool)
    for key, m in slots.items():
        scores[key] = np.clip(m.colour @ seed.colour, 0, 1)
        active[key] = m.second != seed.second
    indices, best = top(scores, active)
    ticks: list[dict] = []
    for t, order in enumerate(indices):
        tick: dict = dict(second=t, frame=t * FPS + 1)
        if t == seed.second:
            tick["seed"] = True
        else:
            suggestions = [
                dict(camera=slots[t, j].camera, xyxy=slots[t, j].xyxy, score=float(scores[t, j]))
                for j in order
                if j >= 0
            ]
            tick["cart_rgb"] = dict(
                state="returned" if best[t] >= CUTOFF else "unknown", suggestions=suggestions
            )
        ticks.append(tick)
    return dict(
        recording="depot",
        mode="retrospective",
        cameras=cameras,
        policy="synthetic",
        cutoffs=dict(cart_rgb=CUTOFF),
        resolution=[W, H],
        seed=dict(
            camera=seed.camera, frame=seed.second * FPS + 1, xyxy=seed.xyxy, second=seed.second
        ),
        ticks=ticks,
    )


def observations(rows: list[Measurement], windows: tuple[Window, ...]) -> dict:
    """Store sparse source samples separately, with no feature vectors or identity claims."""
    measured = {(m.camera, m.second): [m.xyxy] for m in rows}
    return dict(
        version=1,
        recording="depot",
        method="cart_rgb",
        resolution=[W, H],
        samples=[
            dict(camera=str(w.camera), second=t, boxes=measured.get((w.camera, t), []))
            for w in windows
            for t in range(w.start, w.end)
        ],
    )


def generate(
    root: Path,
    *,
    rtsp: bool = False,
    results: bool = True,
    all_seeds: bool = False,
    measure_only: bool = False,
) -> None:
    """Only publish archive.json after every segment has been finalized and decoded."""
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    windows = (Window(1, 0, 4),) if rtsp else WINDOWS
    source: Source = Loopback() if rtsp else Generated()
    rows = []
    segments = []
    for w in windows:
        seg = w.segment()
        dest = root / str(seg["path"])
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        source.record(w, dest)
        for t, image in enumerate(decoded(dest, w.end - w.start), w.start):
            if results and (m := measure(image, w.camera, t)) is not None:
                rows.append(m)
        segments.append(seg)

    manifest: dict = dict(
        version=1,
        recording="depot",
        originUtc=iso(EPOCH),
        segments=segments,
        source="synthetic-loopback" if rtsp else "synthetic",
    )
    if results:
        private_write(root / "measurements.json", observations(rows, windows))
        manifest["measurements"] = "measurements.json"
    if results and not measure_only:
        cameras = sorted({w.camera for w in windows})
        seconds = max(w.end for w in windows)
        seed = next(m for m in rows if m.camera == 1 and m.second == 3)
        private_write(root / "search.json", query(rows, seed, cameras, seconds))
        manifest["search"] = "search.json"
        if all_seeds:
            # Static generated backgrounds are only for annotating the synthetic graph.
            for camera in cameras:
                background(camera).save(root / f"scene-{camera}.jpg", quality=91)
            queries = {f"{m.camera}/{m.second}": query(rows, m, cameras, seconds) for m in rows}
            private_write(root / "queries.json", queries)
    private_write(root / "archive.json", manifest)


def sample(cache: Path) -> Path:
    """Cache derived synthetic files only. A code change gets a new generation."""
    digest = hashlib.sha256()
    for name in ("demo.py", "scene.py", "sources.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    output = cache / digest.hexdigest()[:16]
    if not output.exists():
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / "depot"
            print("Rendering the synthetic depot and measuring decoded recordings…", flush=True)
            generate(part, all_seeds=True)
            part.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New private directory")
    parser.add_argument(
        "--loopback", action="store_true", help="Only 4 s of generated video over local RTSP/TCP"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--video-only", action="store_true", help="Omit both result sidecars")
    mode.add_argument(
        "--measure-only", action="store_true", help="Save box samples without a query"
    )
    mode.add_argument(
        "--all-seeds", action="store_true", help="Measure a separate synthetic query per cart"
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.out.exists():
        parser.error("Use a new directory")
    generate(
        args.out,
        rtsp=args.loopback,
        results=not args.video_only,
        all_seeds=args.all_seeds,
        measure_only=args.measure_only,
    )
    print("Wrote local demo archive", args.out / "archive.json")


if __name__ == "__main__":
    main()
