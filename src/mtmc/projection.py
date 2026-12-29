"""Localize a selected box in simultaneous views without assuming a single correct camera."""

from dataclasses import dataclass

import numpy as np

from .appearance import Columns, Probe
from .diffusion import Diffusion, Ranker
from .graph import DIST
from .links import Predictor
from .scene import SEVEN

METHODS = ("projection", "projection_same", "projection_permuted")


def geometry(
    source: np.ndarray,
    target: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    offset: np.ndarray,
    confidence: np.ndarray,
    overlap: np.ndarray,
) -> Columns:
    """One row per possible projection, with no appearance, tracker or identity columns."""
    same = source == target
    a, b = first[:, 2:] - first[:, :2], second[:, 2:] - second[:, :2]
    if (a <= 0).any() or (b <= 0).any():
        raise ValueError("Expected positive rectangles")
    delta = (second[:, :2] + second[:, 2:] - first[:, :2] - first[:, 2:]) * 0.5
    intersection = (
        np.minimum(first[:, 2:], second[:, 2:]) - np.maximum(first[:, :2], second[:, :2])
    ).clip(min=0)
    area = np.prod(intersection, axis=1)
    z = np.sqrt(a[:, 1] * b[:, 1])
    fields = {
        "same": same,
        "distance": DIST[source, target],
        "motion": np.abs(offset),
        "direction": offset,
        "confidence": confidence,
        "overlap": overlap,
        "dx": np.abs(delta[:, 0]) / z,
        "dy": np.abs(delta[:, 1]) / z,
        "height_ratio": np.log(a[:, 1] / b[:, 1]),
        "width_ratio": np.log(a[:, 0] / b[:, 0]),
        "source_covered": np.where(same, area / np.prod(a, axis=1), 0),
        "target_covered": np.where(same, area / np.prod(b, axis=1), 0),
    }
    for label, view, rect, extent in (("source", source, first, a), ("target", target, second, b)):
        for cam in SEVEN:
            fields[f"{label}_camera_{cam}"] = view == cam
        fields[label + "_cx"] = (rect[:, 0] + rect[:, 2]) * 0.5
        fields[label + "_top"] = rect[:, 1]
        fields[label + "_bottom"] = rect[:, 3]
        fields[label + "_width"] = extent[:, 0]
        fields[label + "_height"] = extent[:, 1]
    return fields


def choices(logits: np.ndarray, cameras: np.ndarray) -> np.ndarray:
    """Condition independent Bernoulli odds on at most one match per camera."""
    if not len(cameras):
        return np.empty(0)
    # A row with one candidate receives its original Bernoulli probability.
    maximum = np.zeros(int(cameras.max()) + 1)
    np.maximum.at(maximum, cameras, logits)
    weights = np.exp(logits - maximum[cameras])
    normal = np.exp(-maximum) + np.bincount(cameras, weights=weights)
    return weights / normal[cameras]


def project(
    net: Diffusion, probe: Probe, estimator: Predictor, *, permute: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    x, seed = net.gallery.x, probe.seed
    i = np.flatnonzero(x.time == seed.t)
    if not len(i):
        return i, np.empty(0)
    left = np.full(len(i), seed.c)
    right = x.cam[i]
    if permute:
        ids = np.r_[0, np.random.default_rng(77).permutation(np.arange(1, 8))]
        left, right = ids[left], ids[right]
    data = geometry(
        left,
        right,
        np.broadcast_to(seed.box, (len(i), 4)),
        x.box[i],
        np.full(len(i), (probe.frame - 1) / 30 - seed.t),
        x.conf[i],
        x.static["overlap"][i],
    )
    return i, choices(estimator.logits(data), right)


def cues(
    net: Diffusion, probe: Probe, i: np.ndarray, weights: np.ndarray, *, same_only: bool = False
) -> Columns:
    """Retain visibility uncertainty. No projected crop becomes another user selection."""
    x = net.gallery.x
    out = {}
    nodes = net.layers[-1]
    same = x.cam[i] == probe.seed.c
    for key, use in (("same", same), ("across", ~same)):
        w = np.where(use, weights, 0.0)
        if same_only and key == "across":
            w.fill(0.0)
        camera = x.cam[i]
        competing = np.bincount(camera, weights=w)[camera] - w
        count = np.bincount(camera)[camera]
        negative = competing / np.maximum(1, count - 1)
        positive = nodes @ (w @ nodes[i])
        out[key + "_final"] = positive
        out[key + "_local"] = net.temporal @ positive
        out[key + "_raw"] = net.gallery.mixed @ (w @ net.gallery.mixed[i])
        out[key + "_rival"] = nodes @ (negative @ nodes[i])
        out[key + "_track"] = np.bincount(x.group[i], weights=w, minlength=len(x.tracks))[x.group]
    return out


@dataclass
class Projection:
    predictor: Predictor
    ranker: Ranker

    def scores(self, net: Diffusion, probe: Probe) -> tuple[Columns, tuple[np.ndarray, np.ndarray]]:
        base = net.fields(probe)
        i, weights = project(net, probe, self.predictor)
        _, permuted = project(net, probe, self.predictor, permute=True)
        # Keep same-camera evidence unchanged in the permutation comparison.
        wrong = np.where(net.gallery.x.cam[i] == probe.seed.c, weights, permuted)
        result = {}
        for method in METHODS:
            extra = cues(
                net,
                probe,
                i,
                wrong if method == "projection_permuted" else weights,
                same_only=method == "projection_same",
            )
            result[method] = net.gallery.x.expand(self.ranker.score(base | extra))
        return result, (i, weights)
