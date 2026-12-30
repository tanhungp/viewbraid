"""Synthetic 30 Hz timing footage with known visible counter and reversing rank."""

import argparse
import os
from pathlib import Path

from PIL import Image, ImageDraw

from mtmc.search import private_write
from studio.demo import measure, observations, query
from studio.sources import Window, decoded, encode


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New folder for silent test files and measured cart ranks",
    )
    os.umask(0o077)
    p = parser.parse_args().out
    p.mkdir(parents=True)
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
