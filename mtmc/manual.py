"""Exact selected-frame crop and optional link to a nearby reporting instant."""

import subprocess
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .download import R
from .scene import Seed, iou
from .tracks import cache


def decode_frame(s, cam, frame):
    # CHIRLA V2 constant 30 FPS, time base 1/30, first PTS 0.
    # Start close to the request, then require the exact timestamp.
    if frame < 1:
        raise ValueError("frame must be one-based")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-copyts",
        "-ss",
        f"{max(0, frame - 31) / 30:.7f}",
        "-i",
        str(R / f"{s}_{cam}.avi"),
        "-vf",
        r"select=eq(pts\,%d)" % (frame - 1),
        "-frames:v",
        "1",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    buf = subprocess.check_output(cmd)
    if len(buf) != 1080 * 720 * 3:
        raise RuntimeError("Missing selected video timestamp")
    return Image.frombytes("RGB", (1080, 720), buf)


@dataclass
class TimedSeed(Seed):
    # -1 explicitly withholds support when the click could not be linked.
    local_token: int


def attach(seed, frame, s, model):
    """Find the click near its true instant. Verify a strong box on the
    same local track at the rounded second. No competing identity label is used.
    Only used in retrospective searches.
    """
    c, t = seed.c, seed.t
    assert abs(30 * t + 1 - frame) <= 15
    step = 30 // model.hz
    tick = ((frame - 1 + step // 2) // step) * (10 // model.hz)
    with np.load(R / f"{s}_{c}.obs.npz") as f:
        d = f["dense"]
    rows = np.flatnonzero((d[:, 0] == tick) & (d[:, 1] >= 0.35))
    token = -1
    if len(rows):
        sim = iou(seed.box[None], d[rows, 2:6])[0]
        if sim.max() >= 0.5:
            track = int(cache(s, c, model.hz)["ids"][rows[sim.argmax()]])
            if track >= 0 and (track * 10 + c) in model.token[t]:
                token = track * 10 + c
    return TimedSeed(t, c, seed.box, seed.feat, seed.col, token)
