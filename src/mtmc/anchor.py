"""Infer which local measurements support a single ambiguous selection."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .appearance import Columns, Features, Probe
from .diffusion import Diffusion, competing_mass
from .graph import DIST, L
from .links import Predictor
from .scene import norm
from .topology import Topology


def local_fields(x: Features, probe: Probe, *, distance: bool = True) -> tuple[np.ndarray, Columns]:
    """Describe each candidate close to the original time, without committing to a track."""
    a = probe.seed
    i = np.flatnonzero(abs(x.time - a.t) <= L)
    b = x.box[i]
    same = x.cam[i] == a.c
    relative = (probe.frame - 1) / 30 - x.time[i]
    size = a.box[2:] - a.box[:2]
    extent = b[:, 2:] - b[:, :2]
    delta = (b[:, :2] + b[:, 2:] - a.box[:2] - a.box[2:]) * 0.5
    h = np.sqrt(size[1] * extent[:, 1])
    intersection = (np.minimum(b[:, 2:], a.box[2:]) - np.maximum(b[:, :2], a.box[:2])).clip(min=0)
    area = np.prod(intersection, axis=1)
    support = x.attachment.weights(a, probe.frame, x.tracks)
    attached = support[x.group[i]]
    values = {
        "near": np.abs(relative),
        "same": same,
        "height_ratio": np.log(extent[:, 1] / size[1]),
        "width_ratio": np.log(extent[:, 0] / size[0]),
        "probe_height": np.full(len(i), size[1]),
        "probe_aspect": np.full(len(i), size[0] / size[1]),
        "dx": np.where(same, np.abs(delta[:, 0]) / h, 0),
        "dy": np.where(same, np.abs(delta[:, 1]) / h, 0),
        "probe_covered": np.where(same, area / np.prod(size), 0),
        "candidate_covered": np.where(same, area / np.prod(extent, axis=1), 0),
        "support": attached,
        "attachment": np.full(len(i), support.sum()),
        "conf": x.conf[i],
        "overlap": x.static["overlap"][i],
        "link": x.static["link"][i],
        "coherence": x.static["coherence"][i],
        "height": x.height[i],
        "aspect": x.static["aspect"][i],
    }
    for name, vector in (("intel", a.feat), ("colour", a.col)):
        values[name] = x.emb[name][i] @ vector
        values[name + "_pooled"] = x.pooled[name][x.group[i]] @ vector
    if distance:
        values["distance"] = DIST[a.c, x.cam[i]]
    return i, values


@dataclass
class Nearby:
    indices: np.ndarray
    weights: np.ndarray

    @classmethod
    def score(
        cls, x: Features, probe: Probe, edge: Predictor, topology: Topology | None
    ) -> "Nearby":
        i, f = local_fields(x, probe, distance=topology is not None)
        if not len(i):
            return cls(i, np.empty(0))
        z = edge.logits(f)
        a = probe.seed
        if topology is not None:
            cam = np.r_[a.c, x.cam[i]]
            boxes = np.vstack((a.box, x.box[i]))
            lag = x.time[i] - a.t
            j = np.arange(1, len(cam))
            left, right = np.where(lag < 0, j, 0), np.where(lag < 0, 0, j)
            z = z + topology.adjustment(left, right, abs(lag), cam, boxes)
        key = x.time[i] * (int(x.cam.max()) + 1) + x.cam[i]
        odds = np.exp(np.clip(z, -40, 40))
        weights = odds / (1 + np.bincount(key, weights=odds)[key])
        return cls(i, weights)

    def evidence(self, net: Diffusion, probe: Probe) -> Columns:
        x = net.gallery.x
        a = net.gallery.anchor(probe)
        nodes = net.layers[-1]
        near = np.zeros(len(x.time))
        near[self.indices] = self.weights
        reference = norm(near @ nodes)
        updated = norm(reference + a)
        local_score = nodes @ reference
        s = nodes @ updated
        beta = net.gallery.settings.temperature
        distribution = softmax(beta * s)
        positive = norm(distribution @ nodes)
        opposite = norm(competing_mass(x, distribution) @ nodes)
        return {
            "near": near,
            "near_reference": local_score,
            "near_walk": net.temporal @ local_score,
            "near_updated": s,
            "near_opposite": nodes @ norm(competing_mass(x, near) @ nodes),
            "neighborhood": nodes @ positive,
            "opposite": nodes @ opposite,
        }
