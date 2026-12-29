"""One verified decode pass per camera. All scoring instants use the original decoder and networks."""

import argparse
import json
import subprocess
import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .ann import annotations
from .download import R, manifest
from .vision import crop, predict, verify

if TYPE_CHECKING:
    from openvino import CompiledModel

    pd: CompiledModel
    pr: CompiledModel


def worker():
    global pd, pr
    import openvino as ov

    core = ov.Core()
    pd, pr = (
        core.compile_model(
            core.read_model(str(R / (k + ".xml"))),
            "CPU",
            {
                "INFERENCE_NUM_THREADS": 1,
                "INFERENCE_PRECISION_HINT": "f32",
                "PERFORMANCE_HINT": "LATENCY",
                "ENABLE_CPU_PINNING": False,
            },
        )
        for k in ["pd", "pr"]
    )


def frames(video, hz, decode_threads=1):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate",
                "-of",
                "json",
                str(video),
            ]
        )
    )["streams"][0]
    assert (info["width"], info["height"], info["avg_frame_rate"]) == (
        1080,
        720,
        "30/1",
    )
    n = int(info["nb_frames"])
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        str(decode_threads),
        "-v",
        "error",
        "-i",
        str(video),
        "-filter_threads",
        "1",
        "-vf",
        r"select=not(mod(n\,%d))" % (30 // hz),
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        assert p.stdout is not None
        for k in range(0, n, 30 // hz):
            pixels = p.stdout.read(1080 * 720 * 3)
            if len(pixels) != 1080 * 720 * 3:
                raise ValueError((video, k))
            yield k // (30 // hz), Image.frombytes("RGB", (1080, 720), pixels)
        assert not p.stdout.read() and p.wait() == 0


def extract(name, outdir=R, decode_threads=1, *, full_rate=False):
    video = R / name
    stem = video.stem
    s, c = stem.split("_")
    verify(name)
    verify(stem + ".json")
    gt = annotations(s, int(c))
    hz = 1 if s == "004" and not full_rate else 10
    start = time.monotonic()
    boxes: list[list[float]] = []
    labels = []
    lv = []
    dv = []
    dense = []
    print("start", name, hz, flush=True)
    for k, frame in frames(video, hz, decode_threads):
        base = k % hz == 0
        t = k // hz
        rows = predict(pd, frame, (544, 320)).reshape(-1, 7)
        for r in rows:
            if r[0] < 0 or r[1] != 1 or r[2] < 0.20:
                continue
            xy = np.rint(r[3:7].clip(0, 1) * [1080, 720, 1080, 720]).astype(int)
            if xy[2] - xy[0] < 3 or xy[3] - xy[1] < 8:
                continue
            j = -1
            if base:
                j = len(boxes)
                boxes.append([t, r[2], *xy])
                dv.append(crop(pr, frame, xy))
            dense.append([k, r[2], *xy, j])
        if base:
            for pid, x, y, w, b in gt.get(t * 30 + 1, []):
                bb = [max(0, x), max(0, y), min(1080, w), min(720, b)]
                if bb[2] <= bb[0] or bb[3] <= bb[1]:
                    continue
                labels.append([t, pid, *bb])
                lv.append(crop(pr, frame, bb))
        if (k + 1) % 500 == 0:
            print("processed", name, k + 1, round(time.monotonic() - start, 1), flush=True)
    assert abs(t + 1 - (max(gt) + 29) // 30) <= 1
    tmp = outdir / (stem + ".tmp.npz")
    np.savez(
        tmp,
        n=t + 1,
        hz=hz,
        frames=k + 1,
        labels=np.array(labels).reshape(-1, 6),
        lv=np.array(lv, dtype="f").reshape(-1, 512),
        actual=np.array(boxes).reshape(-1, 6),
        dv=np.array(dv, dtype="f").reshape(-1, 512),
        dense=np.array(dense).reshape(-1, 7),
    )
    tmp.replace(outdir / (stem + ".obs.npz"))
    print(
        "done",
        stem,
        k + 1,
        len(boxes),
        len(dense),
        round(time.monotonic() - start, 1),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--example", action="store_true", help="Index recording 025, cameras 3, 4, 6 and 7 only"
    )
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--recordings", nargs="+", help="Index only these recording IDs")
    ap.add_argument(
        "--study", action="store_true", help="Index every V2 camera at 10 Hz, including 004"
    )
    a = ap.parse_args()
    for k in ["pd.xml", "pd.bin", "pr.bin", "pr.xml"]:
        verify(k)
    if a.workers < 1:
        ap.error("workers must be positive")
    from .download import selected_videos

    if a.example and a.recordings:
        ap.error("Choose either the example or a list of recordings")
    pending = []
    for k in selected_videos(manifest(study=a.study), a.recordings):
        if not k.endswith(".avi"):
            continue
        path = R / (k[:-4] + ".obs.npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as source:
                if not a.study or int(source["hz"]) == 10:
                    continue
        pending.append(k)
    if a.example:
        pending = [k for k in pending if k[:5] in {"025_3", "025_4", "025_6", "025_7"}]
    tasks: list[Future[None]] = []
    with ProcessPoolExecutor(a.workers, initializer=worker) as pool:
        while pending or tasks:
            for f in list(tasks):
                if f.done():
                    f.result()
                    tasks.remove(f)
            for k in list(pending):
                if len(tasks) >= a.workers:
                    break
                if a.watch and (not (R / k).exists() or not (R / (k[:-4] + ".json")).exists()):
                    continue
                pending.remove(k)
                tasks.append(pool.submit(extract, k, full_rate=a.study))
            if pending or tasks:
                time.sleep(2)


if __name__ == "__main__":
    main()
