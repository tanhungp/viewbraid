"""Synthetic 30 Hz timing footage with known visible counter and reversing rank."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from mtmc.search import private_write
from studio.demo import measure, observations, query
from studio.sources import Window, command, decoded, encode


def frames(w):
    for i in range(w.start * 30, w.end * 30):
        im = Image.new("RGB", (768, 432), "#172f37")
        draw = ImageDraw.Draw(im)
        draw.text(
            (30, 40),
            f"CAM {w.camera}    {i / 30:07.3f} s    f{i + 1:03}",
            fill="white",
            font_size=35,
        )
        for b in range(9):
            draw.rectangle(
                (30 + b * 30, 110, 54 + b * 30, 134), fill="white" if i >> b & 1 else "black"
            )
        x = 30 + 2 * i if w.camera == 1 else 648 - 2 * i
        red = (w.camera == 1) == (i < 120 or i >= 180)
        draw.rectangle((x, 198, x + 80, 276), fill="#fc4b16" if red else "#1b61fa")
        draw.rectangle((30, 382, 30 + (i % 30) * 22, 394), fill="#d4e0dc")
        yield im


def sources(root: Path) -> None:
    """An ordinary folder and an optional manifest with a known offset, no saved analysis."""
    encode(frames(Window(1, 0, 5)), root / "Main view.mp4")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "input.mp4"
        encode(frames(Window(2, 0, 5)), path)
        subprocess.run(
            command(
                "-i",
                str(path),
                "-an",
                "-vf",
                "select='if(lt(t,2.05),not(mod(n,3)),not(mod(n,2)))'",
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "demux",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-bf",
                "2",
                str(root / "Side view.mp4"),
            ),
            check=True,
        )
    private_write(
        root / "offsets.json",
        {
            "version": 1,
            "clock": "elapsed",
            "recording": "offset",
            "segments": [
                {"camera": "Main", "path": "Main view.mp4", "startMs": 0},
                {"camera": "Side", "path": "Side view.mp4", "startMs": 125},
            ],
        },
    )
    print(
        f"Generated silent clips in {root}. Use --aligned for a shared start, or offsets.json for a 125 ms test offset."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New folder for silent test files and measured cart ranks",
    )
    os.umask(0o077)
    parser.add_argument(
        "--sources",
        action="store_true",
        help="Create ordinary MP4s with different frame cadences for studio.collection",
    )
    args = parser.parse_args()
    p = args.out
    if p.exists() or p.is_symlink():
        parser.error("Choose a new --out folder")
    p.mkdir(parents=True)
    if args.sources:
        sources(p)
        raise SystemExit
    windows = (Window(1, 0, 5), Window(1, 5, 10), Window(2, 0, 7), Window(2, 8, 10))
    rows = []
    segments = []
    for w in windows:
        name = f"Camera {w.camera} part {w.start}.mp4"
        encode(frames(w), p / name)
        for t, im in enumerate(decoded(p / name, w.end - w.start), w.start):
            m = measure(im, w.camera, t)
            assert m
            rows.append(m)
        segments.append(
            dict(
                path=name,
                camera=str(w.camera),
                startMs=w.start * 1000,
                durationMs=(w.end - w.start) * 1000,
            )
        )
    result = query(rows, rows[0], [1, 2], 10)
    private_write(p / "search.json", result)
    private_write(p / "measurements.json", observations(rows, windows))
    private_write(
        p / "archive.json",
        dict(
            version=1,
            clock="elapsed",
            recording="depot",
            segments=segments,
            measurements="measurements.json",
            search="search.json",
        ),
    )
    print(
        f"Open {p} in Archive. Red leads in C1 until 4 s, C2 until 6 s, then C1. Camera 2 has a gap from 7–8 s."
    )
