"""Independent per-frame proposals on authorized local clips. No references or association."""

from pathlib import Path

import numpy as np
from PIL import Image

from .mediafiles import Timing, pixels

DETECTOR = "person-detection-retail-0013"
CHANGE = "luma-change"


def detector():
    """Compile only the pinned Intel detector if explicitly requested. No network fallback."""
    from mtmc.download import R, check, manifest

    known = manifest()
    for key in ("pd.xml", "pd.bin"):
        if not check(R / key, known[key]):
            raise ValueError(
                f"Missing or unverified {key} in MTMC_CACHE. See docs/local-recordings.md "
                "for detector setup or use --analysis motion without weights."
            )
    import openvino as ov

    core = ov.Core()
    return core.compile_model(
        core.read_model(str(R / "pd.xml")),
        "CPU",
        {
            "INFERENCE_NUM_THREADS": 2,
            "INFERENCE_PRECISION_HINT": "f32",
            "PERFORMANCE_HINT": "LATENCY",
            "ENABLE_CPU_PINNING": False,
        },
    )


def detections(raw: bytes, width: int, height: int, model) -> list[dict]:
    from mtmc.vision import predict

    # Reuse the model's BGR convention. FFmpeg has resized to detector input size.
    rows = predict(model, Image.frombytes("RGB", (544, 320), raw), (544, 320)).reshape(-1, 7)
    boxes = []
    for row in rows:
        if row[0] < 0 or row[1] != 1 or row[2] < 0.20:
            continue
        xy = np.rint(row[3:7].clip(0, 1) * [width, height, width, height]).astype(int).tolist()
        if xy[0] < xy[2] and xy[1] < xy[3]:
            boxes.append({"xyxy": xy, "score": float(row[2])})
    return boxes


def change(before: bytes, now: bytes, width: int, height: int) -> list[dict]:
    """One extent of changed pixels per view. The fraction is not an object score."""
    a = np.frombuffer(before, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(now, dtype=np.uint8)
    changed = (np.abs(a - b) >= 24).reshape(108, 192)
    y, x = np.nonzero(changed)
    if not len(x):
        return []
    box = [
        int(x.min()) * width // 192,
        int(y.min()) * height // 108,
        ((int(x.max()) + 1) * width + 191) // 192,
        ((int(y.max()) + 1) * height + 107) // 108,
    ]
    return [{"xyxy": box, "score": float(changed.mean())}]


def observations(path: Path, times: Timing, offset_ms: int, duration_ms: int, model) -> list[dict]:
    indices = times.samples(offset_ms, duration_ms)
    samples = []
    previous = None
    for frame, second, data in pixels(path, times, indices, model is not None):
        sample = {"frame": frame, "second": second, "ptsUs": times.pts_us[frame - 1]}
        boxes = []
        if model is not None:
            boxes = detections(data, times.width, times.height, model)
        elif previous is not None:
            boxes = change(previous, data, times.width, times.height)
        else:
            # Do not compare across a cut. A baseline is neither a detection nor a negative.
            sample["baseline"] = True
        previous = data
        samples.append({**sample, "boxes": boxes})
        if len(samples) % 60 == 0:
            print(f"  Analyzed {len(samples)}/{len(indices)} samples", flush=True)
    return samples
