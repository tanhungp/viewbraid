"""Shared crop, detector and model helpers. See dense.py for extraction."""

import json

import numpy as np
from PIL import Image

from .download import ROOT, R, check

M = json.loads((ROOT / "manifests" / "baseline.json").read_text())


def verify(k):
    if not check(R / k, M[k]):
        raise ValueError("Unverified input " + k)


def models():
    import openvino as ov

    for k in ["pd.bin", "pd.xml", "pr.bin", "pr.xml"]:
        verify(k)
    core = ov.Core()
    return tuple(
        core.compile_model(
            core.read_model(str(R / (k + ".xml"))),
            "CPU",
            {
                "INFERENCE_NUM_THREADS": 3,
                "INFERENCE_PRECISION_HINT": "f32",
                "PERFORMANCE_HINT": "LATENCY",
            },
        )
        for k in ["pd", "pr"]
    )


def predict(m, im, size):
    x = np.asarray(im.resize(size, Image.Resampling.BILINEAR))[:, :, ::-1]
    return m(x.transpose(2, 0, 1)[None].astype("f", order="C"))[0].copy()


def crop(pr, frame, xy):
    im = frame.crop(tuple(xy)).resize((128, 256), Image.Resampling.BICUBIC)
    rgb = np.asarray(im)
    v = pr(rgb[:, :, ::-1].transpose(2, 0, 1)[None].astype("f", order="C"))[0].reshape(-1).copy()
    # Four colour stripes for a secondary control.
    a = rgb[:, 24:104].astype("i") // 64
    b = a[:, :, 0] * 16 + a[:, :, 1] * 4 + a[:, :, 2]
    u = np.sqrt(
        np.stack([np.bincount(z.ravel(), minlength=64) for z in np.split(b, 4)]).ravel()
    ).astype("f")
    return np.r_[v / max(1e-9, np.linalg.norm(v)), u / np.linalg.norm(u)]
